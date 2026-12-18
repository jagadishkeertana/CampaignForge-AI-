"""Pillar 7 requirement 4: the Visual Designer with the Cloudflare FLUX provider, offline.

A fake opener stands in for the network. A square FLUX image becomes each platform size by
cropping (never stretching), with the headline and CTA drawn on it. HTTP 401 / 429, a timeout
and a garbage reply fall back to placeholder banners with a visible warning and a complete kit.
CAMPAIGNFORGE_IMAGES picks the provider in the API. No network, no keys, no .env.
"""
from __future__ import annotations

import io
import urllib.error
import zipfile
from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from campaignforge.api.app import create_app
from campaignforge.config import Settings
from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import stage_banners
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import PLATFORM_SPECS, CampaignBlueprint
from campaignforge.studio.graph import StudioDeps
from campaignforge.tools.banner import BANNER_SIZES, CloudflareFluxProvider, build_banner_tool
from campaignforge.tools.registry import ToolRegistry

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini
    from tests.test_orchestrator import BLUEPRINT
    from tests.test_studio_graph import FakeCritic
except ImportError:  # pragma: no cover
    from rag_fakes import FakeEmbedder, FakeGemini
    from test_orchestrator import BLUEPRINT
    from test_studio_graph import FakeCritic

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
RED, BLUE, BRAND = (200, 30, 30), (30, 30, 200), "#22CC66"
CELL = 64  # checkerboard cell of the fake 1024x1024 FLUX image


def checkerboard(size=1024) -> bytes:
    image = Image.new("RGB", (size, size), RED)
    for y in range(0, size, CELL):
        for x in range(0, size, CELL):
            if (x // CELL + y // CELL) % 2:
                image.paste(BLUE, (x, y, x + CELL, y + CELL))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def flux(opener) -> CloudflareFluxProvider:
    return CloudflareFluxProvider("a" * 32, "secret-token", opener=opener)


def ok_opener(request, timeout):
    return checkerboard()


def raises(exc):
    def opener(request, timeout):
        raise exc
    return opener


FAILURES = {
    "http_401": raises(urllib.error.HTTPError("u", 401, "unauthorized", {}, None)),
    "http_429": raises(urllib.error.HTTPError("u", 429, "rate limited", {}, None)),
    "timeout": raises(TimeoutError("timed out")),
    "garbage": lambda request, timeout: b"<html>Bad gateway</html>",
}


def banners(tmp_path, provider):
    registry = ToolRegistry()
    registry.register(build_banner_tool(output_dir=tmp_path, image_provider=provider))
    blueprint = CampaignBlueprint.model_validate(BLUEPRINT)
    return stage_banners(registry, blueprint, BRAND), blueprint


def runs(line: list[bool]) -> list[int]:
    """Lengths of the inner runs of equal values (the first and last may be cut by the crop)."""
    out, count = [], 1
    for a, b in zip(line, line[1:]):
        if a == b:
            count += 1
        else:
            out.append(count)
            count = 1
    return out[1:]


# ---------- FLUX success: exact sizes, crop not stretch, text on top -----------------------
def test_square_flux_image_becomes_every_platform_size_by_cropping(tmp_path):
    (made, warnings), blueprint = banners(tmp_path, flux(ok_opener))
    assert warnings == []                                          # FLUX background, no fallback
    expected = {p.value: (w, h) for p, (_, w, h) in PLATFORM_SPECS.items()}
    assert expected == {"linkedin": (1200, 628), "instagram": (1080, 1080), "youtube": (1280, 720)}
    for platform, path in made.items():
        image = Image.open(path).convert("RGB")
        width, height = image.size
        assert (width, height) == expected[platform] == BANNER_SIZES[platform]
        scale = max(width, height) / 1024                          # ImageOps.fit: cover, then crop
        is_blue = lambda xy: image.getpixel(xy)[2] > image.getpixel(xy)[0]  # noqa: E731
        # Top band (no text there): a cell is as tall as it is wide, so nothing was stretched.
        row = runs([is_blue((x, 5)) for x in range(width)])
        col = runs([is_blue((5, y)) for y in range(height // 3)])
        assert row and col
        assert all(abs(r - CELL * scale) <= 2 for r in row), (platform, row)
        assert all(abs(c - CELL * scale) <= 2 for c in col[:-1] or col), (platform, col)


def test_headline_and_cta_are_drawn_on_the_flux_background(tmp_path):
    (made, _), _ = banners(tmp_path, flux(ok_opener))
    for platform, path in made.items():
        image = Image.open(path).convert("RGB")
        width, height = image.size
        bottom = [image.getpixel((x, y)) for y in range(height // 2, height, 3) for x in range(0, width, 3)]
        white = sum(1 for r, g, b in bottom if min(r, g, b) > 235)      # headline text is white
        badge = sum(1 for r, g, b in bottom if g > 150 and r < 80 and b < 140)  # CTA badge in #22CC66
        assert white > 200, (platform, white)
        assert badge > 200, (platform, badge)


# ---------- FLUX failures: placeholder, visible warning, complete kit ----------------------
@pytest.mark.parametrize("kind", sorted(FAILURES))
def test_flux_failure_falls_back_to_placeholder_with_a_warning(tmp_path, kind):
    (made, warnings), _ = banners(tmp_path, flux(FAILURES[kind]))
    assert sorted(made) == ["instagram", "linkedin", "youtube"]
    for platform, path in made.items():
        assert Image.open(path).size == BANNER_SIZES[platform]
    assert len(warnings) == 3 and all("placeholder (fallback:" in w for w in warnings)
    assert all("secret-token" not in w for w in warnings)


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    root = tmp_path_factory.mktemp("flux_brand")
    docs, index = root / "docs", root / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def wait(client, job_id):
    import time
    for _ in range(2400):
        body = client.get(f"/campaigns/{job_id}").json()
        if body["status"] not in ("queued", "running"):
            return body
        time.sleep(0.05)
    raise AssertionError("run did not finish")


@pytest.mark.parametrize("kind", ["http_401", "timeout"])
def test_flux_outage_still_gives_a_complete_kit_with_a_visible_warning(tmp_path, brand, kind):
    docs, index = brand

    def build(config):
        return StudioDeps(client=ToolLLMClient(FakeGemini(), sleep=lambda s: None),
                          grounder=BrandGrounder(index, FakeEmbedder(), docs_dir=docs),
                          critic_llm=LLMClient(FakeCritic(), max_retries=0, sleep=lambda s: None),
                          image_provider=flux(FAILURES[kind]), searcher=lambda q, n, t: [],
                          now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2))

    client = TestClient(create_app(outputs_root=tmp_path / "api", rag_index=index, docs_dir=docs,
                                   build_deps=build))
    job_id = client.post("/campaigns", json={"request": REQUEST, "max_rounds": 0}).json()["id"]
    body = wait(client, job_id)
    assert body["status"] == "done" and body["incomplete"] == [] and body["kit_ready"]
    assert sum("placeholder (fallback:" in w for w in body["warnings"]) == 3   # shown in the UI
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/campaigns/{job_id}/kit").content)).namelist()
    assert len([n for n in names if n.startswith("banners/")]) == 3
    assert "copy_deck.md" in names and "schedule.csv" in names


# ---------- CAMPAIGNFORGE_IMAGES in the API ------------------------------------------------
@pytest.fixture
def offline_defaults(monkeypatch, brand):
    """The API's default dependency builder, with every live object swapped for a fake.
    get_settings is replaced, so no .env is read."""
    import campaignforge.config as config_mod
    import campaignforge.llm.factory as factory
    import campaignforge.run_campaign as run_campaign

    chosen = []
    real_image_provider = run_campaign.image_provider
    monkeypatch.setattr(config_mod, "get_settings", lambda: Settings(_env_file=None, gemini_api_key="k"))
    monkeypatch.setattr(factory, "build_tool_provider", lambda settings, name=None: FakeGemini())
    monkeypatch.setattr(factory, "build_embedder", lambda settings, provider=None: FakeEmbedder())

    def spy(choice, settings):
        chosen.append(choice)
        return real_image_provider(choice, settings)  # flux without keys -> ConfigError, no network

    monkeypatch.setattr(run_campaign, "image_provider", spy)
    return chosen


def api_status(tmp_path, brand, monkeypatch, images):
    docs, index = brand
    if images is None:
        monkeypatch.delenv("CAMPAIGNFORGE_IMAGES", raising=False)
    else:
        monkeypatch.setenv("CAMPAIGNFORGE_IMAGES", images)
    client = TestClient(create_app(outputs_root=tmp_path / "api", rag_index=index, docs_dir=docs,
                                   memory_path=tmp_path / "mem.db"))
    job_id = client.post("/campaigns", json={"request": REQUEST, "max_rounds": 0}).json()["id"]
    return wait(client, job_id)


def test_images_setting_defaults_to_placeholder(tmp_path, brand, monkeypatch, offline_defaults):
    body = api_status(tmp_path, brand, monkeypatch, None)
    assert offline_defaults == ["placeholder"]
    assert body["status"] in ("done", "partial") and body["error"] is None


def test_images_flux_without_keys_fails_clearly_before_any_llm_call(tmp_path, brand, monkeypatch,
                                                                     offline_defaults):
    body = api_status(tmp_path, brand, monkeypatch, "flux")
    assert offline_defaults == ["flux"]
    assert body["status"] == "failed" and "CLOUDFLARE" in body["error"] and body["events"] == []


def test_images_setting_rejects_unknown_values(tmp_path, brand, monkeypatch, offline_defaults):
    body = api_status(tmp_path, brand, monkeypatch, "dalle")
    assert body["status"] == "failed" and "CAMPAIGNFORGE_IMAGES must be placeholder or flux" in body["error"]
    assert offline_defaults == []


def test_compose_and_env_example_document_the_images_setting():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    compose = (root / "docker-compose.yml").read_text("utf-8")
    assert "CAMPAIGNFORGE_IMAGES: ${CAMPAIGNFORGE_IMAGES:-placeholder}" in compose
    example = (root / ".env.example").read_bytes()
    assert b"\r\nCAMPAIGNFORGE_IMAGES=placeholder\r\n" in example
