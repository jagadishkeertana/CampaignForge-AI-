"""Pillar 7 requirement 7, static part: what the Docker files promise, checked without Docker.

These do NOT prove the image builds or runs; that needs `docker build` (see
docs/PILLAR7_TRACEABILITY.md for the commands and the verification status).
"""
from __future__ import annotations

import re
from pathlib import Path

from campaignforge.tools.banner import FONT_CANDIDATES

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text("utf-8")
IGNORE = (ROOT / ".dockerignore").read_text("utf-8").splitlines()
COMPOSE = (ROOT / "docker-compose.yml").read_text("utf-8")


def instructions() -> list[str]:
    joined = re.sub(r"\\\n\s*", " ", DOCKERFILE)
    return [line.strip() for line in joined.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_base_image_user_and_ports():
    lines = instructions()
    assert lines[0] == "FROM python:3.11-slim"
    users = [line.split()[1] for line in lines if line.startswith("USER ")]
    assert users and users[-1] not in ("root", "0")
    assert "EXPOSE 8000 8501" in lines
    assert lines[-1].startswith("CMD ") and "uvicorn" in lines[-1] and "0.0.0.0" in lines[-1]


def test_bold_font_for_the_banners_is_installed():
    assert "DejaVuSans-Bold.ttf" in FONT_CANDIDATES      # the one Debian ships
    apt = next(line for line in instructions() if "apt-get install" in line)
    assert "fonts-dejavu-core" in apt and "--no-install-recommends" in apt


def test_no_env_file_reaches_the_image():
    assert ".env" in IGNORE and ".env.*" in IGNORE and "outputs/" in IGNORE and ".venv/" in IGNORE
    copies = [line for line in instructions() if line.startswith(("COPY ", "ADD "))]
    assert copies and all(".env" not in line and not line.startswith("COPY . ") for line in copies)


def test_outputs_writable_by_the_app_user_only():
    run = next(line for line in instructions() if "useradd" in line)
    assert "chown -R app:app /app/outputs" in run


def test_compose_passes_keys_at_run_time_and_mounts_outputs():
    assert "env_file: .env" in COMPOSE and "./outputs:/app/outputs" in COMPOSE
    assert "CAMPAIGNFORGE_IMAGES: ${CAMPAIGNFORGE_IMAGES:-placeholder}" in COMPOSE
    assert "CAMPAIGNFORGE_API_URL: http://api:8000" in COMPOSE
    assert "streamlit" in COMPOSE and "condition: service_healthy" in COMPOSE
