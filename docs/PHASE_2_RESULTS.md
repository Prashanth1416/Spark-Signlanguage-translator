# SPARK — Phase 2 Results (`D:\SPARK-integration`)

**Date:** 2026-12-25  
**Scope:** Safe foundation implementation only (no Phase 3 work, no app replacement, no model modification/retraining).

---

## 1. Files Created or Modified

### Created
- `backups/requirements.txt.bak` — exact backup of original `requirements.txt` prior to editing.
- `backend/__init__.py`
- `backend/security.py` — stdlib env-based secret key + salted PBKDF2-HMAC-SHA256 hashing + constant-time verification.
- `config/vocabulary.json` — 40 candidate ISL signs (`isl_001`–`isl_040`), all marked `pending_isl_reference`.
- `ml/__init__.py`
- `ml/landmark_processor.py` — `norm_v1_126` normalized 126-D feature processor supporting **both** MediaPipe Tasks API (`hand_landmarks`/`handedness`) and legacy Solutions API (`multi_hand_landmarks`/`multi_handedness`).
- `tests/__init__.py`
- `tests/test_landmark_processor.py`
- `tests/test_vocabulary.py`
- `tests/test_security.py`
- `tests/test_model_artifacts.py`
- `docs/PHASE_2_RESULTS.md` (this file)

### Modified
- `requirements.txt` — replaced typo/invalid package `google-translator` with `gTTS==2.5.1`, added `pandas` and `scikit-learn` for ML pipeline, documented Python `3.10.x` pins (backup stored in `backups/requirements.txt.bak`).

### Preserved Unchanged
- `app.py`, `app_phase1.py`, `phase1/enhancements.py`, `phase1/grammar.py`
- `templates/*`, `static/*` (including `static/images/*`, `static/css/style.css`, `static/js/app.js`)
- `dictionary/signs.json`
- `models/hand_landmarker.task` (7,819,105 bytes)
- `src/*`, `check_versions.py`, `README.md`, `.gitignore`

---

## 2. Implementation Details & Future Integration Guide

### `backend/security.py`
- `get_secret_key(env_var="SECRET_KEY")`: reads secret from environment; raises `RuntimeError` if missing when `SPARK_ENV=production`; generates CSPRNG fallback in dev.
- `hash_password(password)` / `verify_password(password, stored_hash)`: salted PBKDF2-HMAC-SHA256 (`260,000` iterations, 16-byte salt, `hmac.compare_digest`).
- **Future integration (Phase 3+):** Replace hardcoded `app.secret_key = "spark_secret_key_change_later"` in `app_phase1.py` with `get_secret_key()`, move MySQL credentials out of source to environment variables (or standardize on SQLite), and optionally standardize hashing helpers (note `app_phase1.py` currently uses `werkzeug.security`).

### `ml/landmark_processor.py` (`norm_v1_126`)
- Supports **both** MediaPipe APIs present in `D:\SPARK-integration`:
  - Tasks API (`app.py`, `app_phase1.py`): `hand_landmarks`, `handedness` (`.category_name`).
  - Solutions API (`src/*.py`): `multi_hand_landmarks`, `multi_handedness` (`.classification[0].label`).
- Slot assignment: `"Left"` → indices `0..62`, `"Right"` → indices `63..125`, zero-padded when missing; wrist-X fallback only when handedness is absent/collides.
- Normalization:
  - Both hands: shared mid-wrist origin + mean palm scale (`||lm[9] - lm[0]||_2`), preserving relative inter-hand geometry.
  - One hand: wrist origin + palm scale.
  - Zero hands: 126 zeros.
- Validation: rejects wrong landmark count (≠ 21), > 2 hands, mismatched handedness length, `NaN`/`Inf`, and degenerate palm scale (`< 1e-6`).
- **CRITICAL COMPATIBILITY RULE:** Never pass `norm_v1_126` vectors into the legacy raw-coordinate `models/twohand_mlp.h5` model. Keep the normalized pipeline separate until a new model is trained on `norm_v1_126` data.

### `config/vocabulary.json`
- 40 unique candidate ISL sign entries with `id`, `label` (unique uppercase), `display_name`, `type` (`static`/`dynamic`), `category`, `description`, `aliases`, `avatar_animation_id` (`null`), and `verification_status` (`pending_isl_reference`).
- Does **not** alter `dictionary/signs.json` or any model labels.

---

## 3. Baseline Findings & Integration Risks Discovered

1. **Missing MLP artifacts in `D:\SPARK-integration\models\`**: Only `hand_landmarker.task` exists. `twohand_mlp.h5` and `twohand_label_classes.npy` are excluded by `.gitignore` and absent, so `app.py` and `app_phase1.py` fail on startup without them.
2. **MediaPipe API split**: `app.py`/`app_phase1.py` use the modern Tasks API (`HandLandmarker`), whereas `src/*.py` use the legacy Solutions API (`mp.solutions.hands`).
3. **Unordered raw landmarks in Flask apps**: Both `app.py` and `app_phase1.py` iterate `for hand in result.hand_landmarks[:2]:` without handedness sorting or normalization.
4. **Bugs in existing code (preserved untouched in Phase 2)**:
   - `static/js/app.js` lines 284–290: top-level `if (data.sentence !== undefined)` throws `ReferenceError: data is not defined` on every page load.
   - `static/js/app.js` line 232: calls `/api/translate-word`, which is not defined in `app.py` or `app_phase1.py`.
   - `static/js/app.js` line 275: references `/static/signs/${sign.file}`, but `static/signs/` does not exist.
   - `app_phase1.py` line 284: `finalized_sentence` can raise `UnboundLocalError` when no hands are detected or `confidence <= 0.6`.
   - `app_phase1.py` lines 56–63: hardcoded MySQL credentials (`root` / `123456`) and hardcoded `app.secret_key`.
   - `app_phase1.py` line 209: bare `except:` catches all DB errors as `"Username already exists"`.
   - `app.py` lines 20–21: duplicate `from mediapipe.tasks.python import vision`.
5. **No dataset CSVs** exist in `D:\SPARK-integration`.

---

## 4. Test Commands & Actual Results

Command executed:
```powershell
Set-Location "D:\SPARK-integration"; python -B -m unittest discover -s tests -v
```

Actual output summary:
- **`Ran 14 tests in 0.432s — OK (skipped=2)`**
  - `test_landmark_processor.py`: **6/6 passed** (no hands, Tasks API single right hand, Tasks API crossed two hands, Solutions API single left hand, translation/scale invariance, invalid input rejections).
  - `test_vocabulary.py`: **2/2 passed** (40 signs, unique IDs & case-insensitive unique labels, schema & `pending_isl_reference` status).
  - `test_security.py`: **3/3 passed** (salted PBKDF2 hash/verify, empty password rejection, env `SECRET_KEY` loading).
  - `test_model_artifacts.py`: **1/3 passed, 2 skipped**:
    - `test_hand_landmarker_task_exists_and_non_empty`: **ok**
    - `test_mlp_model_and_labels_presence_check`: **skipped** (`twohand_mlp.h5` / `twohand_label_classes.npy` not present in `D:\SPARK-integration`)
    - `test_tensorflow_load_smoke_test`: **skipped** (`TensorFlow is not installed in current Python environment.`)

---

## 5. Dependency Compatibility & Limitations

- Local machine has **Python `3.11.9` only** (no Python `3.10.x` installed).
- `tensorflow`, `mediapipe`, `opencv-python`, `h5py`, and `scikit-learn` are **not installed** in system Python `3.11.9`.
- **Recommended compatible Windows environment:** Create a clean **Python `3.10.x`** virtual environment and install the reviewed `requirements.txt` (`tensorflow-cpu==2.13.1`, `mediapipe==0.10.11`, `numpy==1.24.3`, `opencv-python==4.8.1.78`, `protobuf==3.20.3`, `pandas==2.1.4`, `scikit-learn==1.3.2`, `deep-translator==1.11.4`, `gTTS==2.5.1`).
- **Did NOT install packages blindly into Python `3.11.9`.**

---

## 6. Recommended Next Task (Before Phase 3 Training)

1. Install **Python `3.10.x`**, create `.venv`, install `requirements.txt`, and verify live `HandLandmarker` initialization against `models/hand_landmarker.task`.
2. Decide whether to bring a verified `twohand_mlp.h5` / `twohand_label_classes.npy` baseline into `models/` or proceed directly to collecting a fresh `norm_v1_126` dataset against verified `config/vocabulary.json` signs.
3. Fix the runtime bugs in `static/js/app.js` (`data is not defined`) and `app_phase1.py` (`UnboundLocalError: finalized_sentence`, hardcoded credentials/secret) when migrating to the unified backend.
