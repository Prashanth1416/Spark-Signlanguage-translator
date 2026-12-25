"""Public HTML page routes preserving existing Jinja2 templates unchanged."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["pages"])


def _render(request: Request, template_name: str, extra_context: dict | None = None) -> HTMLResponse:
    templates = request.app.state.templates
    context = {"username": "Guest"}
    if extra_context:
        context.update(extra_context)
    return templates.TemplateResponse(request=request, name=template_name, context=context)


@router.get("/", response_class=HTMLResponse)
def home_page(request: Request) -> HTMLResponse:
    return _render(request, "index.html")


@router.get("/translator", response_class=HTMLResponse)
def translator_page(request: Request) -> HTMLResponse:
    return _render(request, "translator.html")


@router.get("/about", response_class=HTMLResponse)
def about_page(request: Request) -> HTMLResponse:
    return _render(request, "about.html")


@router.get("/dictionary", response_class=HTMLResponse)
def dictionary_page(request: Request) -> HTMLResponse:
    return _render(request, "dictionary.html")


@router.get("/learn", response_class=HTMLResponse)
def learn_page(request: Request) -> HTMLResponse:
    return _render(request, "learn.html")
