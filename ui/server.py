"""Proof Desk: the web front end (ui/web) served beside the unchanged CampaignForge API.

    .venv\\Scripts\\python -m uvicorn ui.server:app --port 8000      then open http://localhost:8000

The API keeps its routes, contracts and /docs: this file only adds static files under /app and
a redirect from /. One process serves both on purpose: one origin needs no CORS, and the API must be
one process anyway (one job at a time, with its live progress in memory). Streamlit keeps working against the same port.
"""
from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from campaignforge.api.app import create_app

WEB_DIR = Path(__file__).resolve().parent / "web"

# Windows can map .js to text/plain in the registry; browsers refuse modules served that way.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


class WebFiles(StaticFiles):
    """Static files the browser must revalidate (ETag), so an edit shows on the next load."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_web_app(**api_options) -> FastAPI:
    """The API from create_app(**api_options) plus the front end."""
    web = create_app(**api_options)

    @web.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/app/")

    web.mount("/app", WebFiles(directory=WEB_DIR, html=True), name="web")
    return web


app = create_web_app()
