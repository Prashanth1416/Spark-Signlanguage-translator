"""Isolated inference service with strict feature-schema compatibility checks.

CRITICAL COMPATIBILITY INVARIANT:
  - The legacy two-hand MLP (``models/twohand_mlp.h5``) was trained on RAW,
    unnormalized hand coordinates (``FEATURE_SPEC_LEGACY_RAW = "raw_legacy_v0"``).
  - The new landmark processor (``ml/landmark_processor.py``) produces normalized
    126-D features (``FEATURE_SPEC_VERSION = "norm_v1_126"``).
  - ``predict()`` enforces an exact match between the caller's declared
    ``feature_spec_version`` and the adapter's expected schema, raising
    ``FeatureSchemaError`` immediately on any mismatch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from backend.schemas import ModelSlotStatus, PredictionResult
from ml.landmark_processor import FEATURE_DIM, FEATURE_SPEC_VERSION

FEATURE_SPEC_LEGACY_RAW = "raw_legacy_v0"


class FeatureSchemaError(ValueError):
    """Raised when a feature vector's schema does not match the target model."""


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested on an unloaded or untrained model slot."""


class BaseSignModelAdapter(ABC):
    """Common interface for isolated sign-recognition model adapters."""

    name: str
    feature_spec_version: str
    input_dim: int = FEATURE_DIM

    @property
    @abstractmethod
    def artifact_present(self) -> bool:
        """Return True if the required model artifact files exist on disk."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True if the model is loaded and ready for inference."""

    @abstractmethod
    def status(self) -> ModelSlotStatus:
        """Return non-secret status metadata for health reporting."""

    def validate_features(self, features: np.ndarray, feature_spec_version: str) -> np.ndarray:
        """Enforce exact feature-schema, shape, dtype, and finiteness checks."""
        if feature_spec_version != self.feature_spec_version:
            raise FeatureSchemaError(
                f"Feature schema mismatch for model '{self.name}': "
                f"model expects '{self.feature_spec_version}', "
                f"got '{feature_spec_version}'."
            )
        arr = np.asarray(features, dtype=np.float32)
        if arr.shape == (self.input_dim,):
            arr = arr.reshape(1, self.input_dim)
        elif arr.shape != (1, self.input_dim):
            raise FeatureSchemaError(
                f"Expected feature shape ({self.input_dim},) or (1, {self.input_dim}), "
                f"got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise FeatureSchemaError("Feature vector contains non-finite values (NaN or Inf).")
        return arr

    @abstractmethod
    def predict(self, features: np.ndarray, feature_spec_version: str) -> PredictionResult:
        """Run inference after strict feature-schema validation."""


class LegacyRawMLPAdapter(BaseSignModelAdapter):
    """Read-only adapter for the legacy raw-coordinate `twohand_mlp.h5` model.

    Strictly rejects `norm_v1_126` inputs via `validate_features()`.
    """

    name = "legacy_twohand_mlp"
    feature_spec_version = FEATURE_SPEC_LEGACY_RAW
    input_dim = FEATURE_DIM

    def __init__(self, model_path: Path, labels_path: Path) -> None:
        self._model_path = Path(model_path)
        self._labels_path = Path(labels_path)
        self._model: Any = None
        self._labels: Optional[List[str]] = None

    @property
    def artifact_present(self) -> bool:
        return self._model_path.is_file() and self._labels_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._labels is not None

    def load(self) -> None:
        """Explicitly load the legacy H5 model and labels (read-only)."""
        if not self.artifact_present:
            raise ModelNotReadyError("Legacy MLP model or label artifacts are missing.")
        import tensorflow as tf

        labels_arr = np.load(self._labels_path, allow_pickle=True)
        model = tf.keras.models.load_model(self._model_path, compile=False)
        if model.input_shape != (None, self.input_dim):
            raise FeatureSchemaError(
                f"Unexpected legacy model input shape: {model.input_shape}."
            )
        if model.output_shape != (None, len(labels_arr)):
            raise FeatureSchemaError(
                f"Legacy model outputs ({model.output_shape}) do not match label count ({len(labels_arr)})."
            )
        self._model = model
        self._labels = [str(label) for label in labels_arr]

    def status(self) -> ModelSlotStatus:
        return ModelSlotStatus(
            name=self.name,
            feature_spec_version=self.feature_spec_version,
            status="loaded" if self.is_loaded else ("artifact_present_unloaded" if self.artifact_present else "missing"),
            artifact_present=self.artifact_present,
            loaded=self.is_loaded,
            warning="Raw-coordinate legacy model (67 classes, contains 'SORRY'/'Sorry' case collision). Rejects norm_v1_126.",
        )

    def predict(self, features: np.ndarray, feature_spec_version: str) -> PredictionResult:
        batch = self.validate_features(features, feature_spec_version)
        if not self.is_loaded or self._labels is None:
            raise ModelNotReadyError(f"Model '{self.name}' is not loaded.")
        probs = self._model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        return PredictionResult(
            gesture=self._labels[idx],
            confidence=float(np.clip(probs[idx], 0.0, 1.0)),
            feature_spec_version=self.feature_spec_version,
            model_name=self.name,
            raw_metadata={"class_index": idx, "num_classes": len(self._labels)},
        )


class NormalizedMLPAdapter(BaseSignModelAdapter):
    """Future static-sign MLP adapter bound to the `norm_v1_126` feature schema."""

    name = "normalized_twohand_mlp"
    feature_spec_version = FEATURE_SPEC_VERSION
    input_dim = FEATURE_DIM

    def __init__(self, model_path: Path, labels_path: Path) -> None:
        self._model_path = Path(model_path)
        self._labels_path = Path(labels_path)
        self._model: Any = None
        self._labels: Optional[List[str]] = None

    @property
    def artifact_present(self) -> bool:
        return self._model_path.is_file() and self._labels_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._labels is not None

    def status(self) -> ModelSlotStatus:
        return ModelSlotStatus(
            name=self.name,
            feature_spec_version=self.feature_spec_version,
            status="loaded" if self.is_loaded else "model_not_ready",
            artifact_present=self.artifact_present,
            loaded=self.is_loaded,
            warning=None if self.is_loaded else "Awaiting norm_v1_126 dataset collection and training.",
        )

    def predict(self, features: np.ndarray, feature_spec_version: str) -> PredictionResult:
        self.validate_features(features, feature_spec_version)
        raise ModelNotReadyError(
            f"Model '{self.name}' ({self.feature_spec_version}) is not yet trained or loaded."
        )


class InferenceService:
    """Registry managing isolated model adapters with strict schema enforcement."""

    def __init__(
        self,
        legacy_adapter: LegacyRawMLPAdapter,
        normalized_adapter: NormalizedMLPAdapter,
    ) -> None:
        self.legacy_adapter = legacy_adapter
        self.normalized_adapter = normalized_adapter
        self._adapters = {
            legacy_adapter.name: legacy_adapter,
            normalized_adapter.name: normalized_adapter,
        }

    def list_statuses(self) -> List[ModelSlotStatus]:
        return [adapter.status() for adapter in self._adapters.values()]

    def get_adapter(self, model_name: str) -> BaseSignModelAdapter:
        if model_name not in self._adapters:
            raise KeyError(f"Unknown model slot: '{model_name}'.")
        return self._adapters[model_name]

    def predict(
        self,
        model_name: str,
        features: np.ndarray,
        feature_spec_version: str,
    ) -> PredictionResult:
        adapter = self.get_adapter(model_name)
        return adapter.predict(features, feature_spec_version)
