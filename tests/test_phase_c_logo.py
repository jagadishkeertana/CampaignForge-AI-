"""Phase C fix 9: a logo watermark on every banner ("company logo watermark").

Evidence: tools/banner.compose() could draw a logo, but data/ held no logo file and
api/app.py built StudioDeps without logo_path, so no live banner had one. Offline: placeholder
backgrounds, fake LLMs; settings built with _env_file=None (the real .env is never read).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from campaignforge.config import Settings
from campaignforge.tools.banner import (DEFAULT_LOGO, PROJECT_ROOT, BannerArgs, build_banner_tool,
                                        logo_or_warning, resolve_logo)

ROOT = Path(__file__).resolve().parents[1]
LOGO = ROOT / "data" / "brand" / "logo.png"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- the wordmark: brand documents only -------------------------------------------------
def test_make_logo_takes_name_and_colours_from_the_documents_with_their_page():
    facts = load_script("make_logo").brand_facts()
    assert facts == {"name": ("Zentrova Flow", "Product Fact Sheet, Page 1"),
                     "primary": ("#0F172A", "Brand Style Guide, Page 1"),
                     "accent": ("#3B82F6", "Brand Style Guide, Page 1")}


def test_make_logo_draws_only_the_documented_colours(tmp_path, monkeypatch, capsys):
    module = load_script("make_logo")
    monkeypatch.setattr(module, "OUT", tmp_path / "data" / "brand" / "logo.png")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    assert module.main() == 0
    out = capsys.readouterr().out
    assert "[Brand Style Guide, Page 1]" in out and "says nothing about a logo" in out
    image = Image.open(tmp_path / "data" / "brand" / "logo.png").convert("RGBA")
    assert image.size == module.SIZE and image.getpixel((0, 0))[3] == 0          # transparent corner
    pixels = image.tobytes()
    opaque = [tuple(pixels[i:i + 3]) for i in range(0, len(pixels), 4) if pixels[i + 3] == 255]
    counts = {c: opaque.count(c) for c in set(opaque)}
    primary, accent = (0x0F, 0x17, 0x2A), (0x3B, 0x82, 0xF6)
    top_two = sorted(counts, key=counts.get, reverse=True)[:2]
    assert set(top_two) == {primary, accent}
    # every other opaque pixel is anti-aliasing: a blend of the two documented colours
    for colour in counts:
        assert all(min(p, a) - 2 <= c <= max(p, a) + 2 for c, p, a in zip(colour, primary, accent)), colour


def test_make_logo_refuses_when_a_document_states_nothing(tmp_path, monkeypatch, capsys):
    module = load_script("make_logo")
    monkeypatch.setattr(module, "brand_facts", lambda: {"name": ("X", "Doc, Page 1")})
    monkeypatch.setattr(module, "OUT", tmp_path / "logo.png")
    assert module.main() == 2 and not (tmp_path / "logo.png").exists()
    assert "primary, accent" in capsys.readouterr().out


def test_the_committed_logo_is_a_readable_wordmark():
    assert LOGO.is_file() and DEFAULT_LOGO == Path("data/brand/logo.png")
    with Image.open(LOGO) as image:
        assert image.size == (640, 160) and image.mode == "RGBA"
    assert resolve_logo("data/brand/logo.png") in (Path("data/brand/logo.png"), PROJECT_ROOT / "data/brand/logo.png")
    assert logo_or_warning(resolve_logo(DEFAULT_LOGO)) == (resolve_logo(DEFAULT_LOGO), None)


# ---------- the setting and the warning --------------------------------------------------------
def test_setting_default_and_env_example():
    assert Settings(_env_file=None).campaignforge_logo == "data/brand/logo.png"
    example = (ROOT / ".env.example").read_bytes()
    assert b"\r\nCAMPAIGNFORGE_LOGO=data/brand/logo.png\r\n" in example
    assert example.count(b"\r\n") == example.count(b"\n")        # still CRLF throughout


def test_missing_or_unreadable_logo_is_a_warning_not_an_error(tmp_path):
    assert resolve_logo(None) is None and resolve_logo("  ") is None
    assert logo_or_warning(None) == (None, None)
    path, warning = logo_or_warning(tmp_path / "nope.png")
    assert path is None and "not found" in warning and "CAMPAIGNFORGE_LOGO" in warning
    (tmp_path / "text.png").write_text("not an image", encoding="utf-8")
    path, warning = logo_or_warning(tmp_path / "text.png")
    assert path is None and "not a readable image" in warning


def test_banner_result_records_whether_the_logo_was_applied(tmp_path):
    args = BannerArgs(platform="linkedin", headline="Where does work get stuck?", cta="Book a workflow demo",
                      visual_prompt="An office at dusk", brand_color="#3B82F6")
    plain = build_banner_tool(output_dir=tmp_path / "a").handler(args)
    marked = build_banner_tool(output_dir=tmp_path / "b", logo_path=LOGO).handler(args)
    assert plain["logo_applied"] is False and marked["logo_applied"] is True
    a, b = Image.open(plain["path"]).convert("RGB"), Image.open(marked["path"]).convert("RGB")
    corner = (a.width - 200, 0, a.width, 120)                       # the watermark sits top right
    assert a.crop(corner).tobytes() != b.crop(corner).tobytes()
    assert a.crop((0, a.height - 100, 300, a.height)).tobytes() == b.crop((0, b.height - 100, 300, b.height)).tobytes()


# ---------- the studio: applied, or a warning --------------------------------------------------
@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    try:
        from tests.rag_fakes import FakeEmbedder
    except ImportError:  # pragma: no cover
        from rag_fakes import FakeEmbedder
    root = tmp_path_factory.mktemp("logo_brand")
    write_samples(root / "docs")
    HybridIndex.build(load_folder(root / "docs"), FakeEmbedder()).save(root / "index.npz")
    return root / "docs", root / "index.npz"


def studio_with_logo(tmp_path, brand, logo, monkeypatch):
    try:
        from tests import test_studio_graph as g
    except ImportError:  # pragma: no cover
        import test_studio_graph as g
    from campaignforge.studio import graph
    real = graph.StudioDeps

    def with_logo(*a, **kw):
        return real(*a, **{**kw, "logo_path": logo})
    monkeypatch.setattr(g, "StudioDeps", with_logo)
    state, out, *_ = g.studio(tmp_path, brand, max_rounds=0)
    return state, out


def test_studio_banners_carry_the_logo(tmp_path, brand, monkeypatch):  # noqa: F811
    state, out = studio_with_logo(tmp_path, brand, LOGO, monkeypatch)
    assert state.done and state.banner_logos and all(state.banner_logos.values())
    assert len(state.banner_logos) == len(state.blueprint.creative_briefs)
    assert not any(w.startswith("Logo ") for w in state.warnings)


def test_studio_with_a_missing_logo_finishes_with_a_warning(tmp_path, brand, monkeypatch):  # noqa: F811
    state, out = studio_with_logo(tmp_path, brand, tmp_path / "gone.png", monkeypatch)
    assert state.done and len(state.banners) == len(state.blueprint.creative_briefs)
    assert state.banner_logos and not any(state.banner_logos.values())
    assert sum(w.startswith("Logo ") and "not found" in w for w in state.warnings) == 1


# ---------- where the setting is passed ----------------------------------------------------------
class _Fake:
    name, model = "fake", "fake-model"


def test_api_passes_the_logo_setting(tmp_path, monkeypatch):
    import campaignforge.config as config
    import campaignforge.llm.factory as factory
    from campaignforge.api.app import default_deps_factory
    from campaignforge.studio.state import RunConfig
    monkeypatch.setattr(config, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(factory, "build_tool_provider", lambda settings, name=None: _Fake())
    monkeypatch.setattr(factory, "build_embedder", lambda settings, provider: object())
    monkeypatch.delenv("CAMPAIGNFORGE_IMAGES", raising=False)
    monkeypatch.delenv("CAMPAIGNFORGE_LOGO", raising=False)
    build = default_deps_factory(tmp_path / "index.npz", tmp_path, tmp_path / "memory.db")
    deps = build(RunConfig(request="Launch a campaign", output_dir=tmp_path / "out"))
    assert deps.logo_path == resolve_logo("data/brand/logo.png") and deps.logo_path.is_file()
    monkeypatch.setenv("CAMPAIGNFORGE_LOGO", str(tmp_path / "custom.png"))   # the environment wins
    assert build(RunConfig(request="Launch a campaign", output_dir=tmp_path / "o2")).logo_path == tmp_path / "custom.png"


def test_studio_cli_uses_the_setting_unless_logo_is_given(tmp_path, monkeypatch):
    from campaignforge.studio import cli
    seen = []
    (tmp_path / "index.npz").write_bytes(b"x")
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(cli, "build_tool_provider", lambda settings, name=None: _Fake())
    monkeypatch.setattr(cli, "build_embedder", lambda settings, provider: object())

    def fake_run(config, deps, on_update=None):
        seen.append(deps.logo_path)
        raise cli.CampaignError("stop here")
    monkeypatch.setattr(cli, "run_studio", fake_run)
    base = ["run", "--no-research", "--no-memory", "--rag-index", str(tmp_path / "index.npz"),
            "--output-dir", str(tmp_path / "out"), "Launch a campaign for Zentrova Flow on LinkedIn"]
    cli.main(base)
    assert seen[-1] == resolve_logo("data/brand/logo.png")
    given = tmp_path / "mine.png"
    Image.new("RGBA", (10, 10)).save(given)
    cli.main(base[:1] + ["--logo", str(given), "--overwrite"] + base[1:])
    assert seen[-1] == given


def test_eval_runs_use_the_logo():
    from campaignforge.evals.run import LiveExecutor
    assert LiveExecutor.__dataclass_fields__["logo_path"].default == DEFAULT_LOGO
    assert resolve_logo(DEFAULT_LOGO).is_file()


# ---------- scripts\check_run.py -------------------------------------------------------------------
def test_check_run_reports_the_watermark_per_platform(tmp_path, brand, monkeypatch):  # noqa: F811
    state, out = studio_with_logo(tmp_path, brand, LOGO, monkeypatch)
    rows = load_script("check_run").check(out)
    logo_rows = [r for r in rows if r[1].endswith("banner has logo watermark")]
    assert len(logo_rows) == len(state.blueprint.creative_briefs) and all(r[0] == "PASS" for r in logo_rows)
    data = json.loads((out / "state.json").read_text(encoding="utf-8"))
    data["banner_logos"] = {p: False for p in data["banner_logos"]}
    data["warnings"].append("Logo data/brand/logo.png not found; banners have no logo watermark (CAMPAIGNFORGE_LOGO).")
    (out / "state.json").write_text(json.dumps(data), encoding="utf-8")
    failed = [r for r in load_script("check_run").check(out) if r[1].endswith("banner has logo watermark")]
    assert all(r[0] == "FAIL" and "not found" in r[2] for r in failed)
    del data["banner_logos"]
    (out / "state.json").write_text(json.dumps(data), encoding="utf-8")
    old = [r for r in load_script("check_run").check(out) if r[1].endswith("banner has logo watermark")]
    assert all(r[0] == "WARN" and "not recorded" in r[2] for r in old)
