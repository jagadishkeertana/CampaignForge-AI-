"""Checks that settings, .env.example, requirements, banner sizes and the CLI agree."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaignforge import run_campaign as cli
from campaignforge.config import ConfigError, Settings
from campaignforge.orchestrator import CampaignError, CampaignResult
from campaignforge.schemas.blueprint import PLATFORM_SPECS, CampaignBlueprint
from campaignforge.tools.banner import BANNER_SIZES

ROOT = Path(__file__).resolve().parent.parent
BLUEPRINT = {
    "campaign_name": "Webinar Promotion Campaign",
    "objective": "lead_generation", "duration_days": 10, "total_budget_usd": 3000.0,
    "target_audience": {"persona": "Business Professionals", "industry": "B2B",
                        "company_size": "50-500 employees", "pain_points": ["Staying updated"]},
    "channel_split": {"youtube_pct": 0, "instagram_pct": 0, "linkedin_pct": 100},
    "creative_briefs": [{"platform": "linkedin", "headline": "Join Our Webinar",
                         "primary_text": "Register for our upcoming webinar today.",
                         "cta": "Register now", "visual_prompt": "A modern conference room."}],
    "assumptions": [],
}


def env_example() -> dict[str, str]:
    pairs = (line.split("=", 1) for line in (ROOT / ".env.example").read_text("utf-8").splitlines()
             if "=" in line and not line.startswith("#"))
    return {key.strip(): value.strip() for key, value in pairs}


def test_banner_sizes_match_platform_specs():
    for platform, (ratio, width, height) in PLATFORM_SPECS.items():
        assert BANNER_SIZES[platform.value] == (width, height)
        a, b = (float(x) for x in ratio.split(":"))
        assert width / height == pytest.approx(a / b, abs=0.01)


def test_env_example_covers_every_setting_with_matching_defaults():
    example = env_example()
    for name, field in Settings.model_fields.items():
        assert name.upper() in example, f"{name.upper()} missing from .env.example"
        if field.default not in (None,) and not isinstance(field.default, type(None)):
            assert example[name.upper()] == str(field.default).removesuffix(".0")
    assert not any(v for k, v in example.items() if k.endswith(("_KEY", "_TOKEN")))


def test_requirements_list_the_new_packages():
    text = (ROOT / "requirements.txt").read_text("utf-8").lower()
    assert "pillow" in text and "ddgs" in text


def test_cloudflare_settings():
    assert Settings(_env_file=None).cloudflare_account_id is None
    for account, token in [(None, None), ("a" * 32, None), ("  ", "tok"), ("a" * 32, "  ")]:
        settings = Settings(_env_file=None, cloudflare_account_id=account, cloudflare_api_token=token)
        with pytest.raises(ConfigError, match="CLOUDFLARE"):
            settings.require_cloudflare()
    good = Settings(_env_file=None, cloudflare_account_id=" " + "a" * 32, cloudflare_api_token="s3cr3t-value")
    assert good.require_cloudflare() == ("a" * 32, "s3cr3t-value")
    assert "s3cr3t-value" not in repr(good)  # the token must not leak into logs


# ---- the command line

def run_cli(monkeypatch, argv, settings=None, fake=None):
    settings = settings or Settings(_env_file=None, gemini_api_key="key")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    if fake:
        monkeypatch.setattr(cli, "run_campaign", fake)
        monkeypatch.setattr(cli, "run_campaign_agent", fake)
    return cli.main(argv)


def test_cli_needs_a_gemini_key(monkeypatch, capsys):
    settings = Settings(_env_file=None, gemini_api_key=None)
    assert run_cli(monkeypatch, ["hello"], settings) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err



def test_cli_flux_without_credentials_is_a_clear_error(monkeypatch, capsys):
    assert run_cli(monkeypatch, ["--images", "flux", "hello"]) == 1
    assert "CLOUDFLARE_ACCOUNT_ID" in capsys.readouterr().err


def test_cli_missing_logo_is_a_clear_error(monkeypatch, capsys, tmp_path):
    assert run_cli(monkeypatch, ["--logo", str(tmp_path / "no.png"), "hello"]) == 1
    assert "logo not found" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["--budget", "abc", "x"], ["--start-date", "2030-13-45", "x"], []])
def test_cli_rejects_bad_options(monkeypatch, argv):
    with pytest.raises(SystemExit) as stop:
        run_cli(monkeypatch, argv)
    assert stop.value.code == 2


def test_cli_passes_options_through_and_prints_a_summary(monkeypatch, capsys):
    seen = {}

    def fake(client, request, **kwargs):
        seen.update(request=request, **kwargs)
        blueprint = CampaignBlueprint.model_validate(BLUEPRINT)
        blueprint = blueprint.model_copy(update={"campaign_name": "Gestión señal 日本語"})
        return CampaignResult(blueprint, Path("outputs/copy_deck.md"), Path("outputs/schedule.csv"),
                              {"linkedin": "outputs/banners/x.png"}, [], "", ["a warning"])

    code = run_cli(monkeypatch, ["--budget", "3000", "--days", "10", "--no-research",
                                 "--max-posts", "2", "Promote", "my", "webinar"], fake=fake)
    out = capsys.readouterr().out
    assert code == 0
    assert seen["request"] == "Promote my webinar"
    assert (seen["budget_usd"], seen["duration_days"], seen["do_research"],
            seen["max_posts_per_platform"]) == (3000.0, 10, False, 2)
    assert "Gestión señal 日本語" in out  # non-ASCII text must print
    assert "WARNING: a warning" in out and "LLM calls" in out and "review" in out


def test_cli_turns_run_errors_into_messages(monkeypatch, capsys):
    from campaignforge.orchestrator import CampaignError

    def boom(client, request, **kwargs):
        raise CampaignError("budget step failed: nope")

    assert run_cli(monkeypatch, ["hello"], fake=boom) == 1
    assert "budget step failed" in capsys.readouterr().err


def test_cli_mode_selects_the_runner(monkeypatch):
    used = []

    def tagged(name):
        def fake(client, request, **kwargs):
            used.append(name)
            return CampaignResult(CampaignBlueprint.model_validate(BLUEPRINT), Path("d.md"), Path("s.csv"),
                                  {}, [], "", [])
        return fake

    settings = Settings(_env_file=None, gemini_api_key="key")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "run_campaign", tagged("pipeline"))
    monkeypatch.setattr(cli, "run_campaign_agent", tagged("agent"))
    assert cli.main(["hello"]) == 0  # the agent is the default
    assert cli.main(["--mode", "pipeline", "hello"]) == 0
    assert used == ["agent", "pipeline"]
    with pytest.raises(SystemExit):
        cli.main(["--mode", "nope", "hello"])


def test_cli_provider_flag_selects_claude(monkeypatch, capsys):
    seen = {}

    def fake(client, request, **kwargs):
        seen["provider"] = client._provider.name
        raise CampaignError("stop here")

    settings = Settings(_env_file=None, gemini_api_key="g", anthropic_api_key="a")
    assert run_cli(monkeypatch, ["--provider", "anthropic", "hello"], settings, fake) == 1
    assert seen["provider"] == "anthropic"


def test_cli_claude_without_key_is_a_clear_error(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    assert run_cli(monkeypatch, ["--provider", "anthropic", "hello"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_days_120_fails_cleanly_before_any_llm_call(monkeypatch, tmp_path, capsys):
    """stage_blueprint re-validates its overrides (model_copy skipped validation), and the
    run_campaign command rejects --days 120 with one line, before any model call."""
    from campaignforge.llm.tool_client import ToolLLMClient
    from campaignforge.orchestrator import CampaignError, stage_blueprint
    from tests.rag_fakes import HALLUCINATED

    class NoCalls:
        name, model = "fake", "fake-model"

        def stream(self, *a, **k):
            raise AssertionError("the model was called")

    client = ToolLLMClient(NoCalls(), sleep=lambda s: None)
    for days in (0, 120):
        with pytest.raises(CampaignError, match=rf"--days must be between 1 and 90 \(got {days}\)"):
            stage_blueprint(client, "A campaign on LinkedIn", duration_days=days)

    monkeypatch.setattr(cli, "build_tool_provider", lambda settings, name=None: NoCalls())
    for mode in ("pipeline", "agent"):
        code = run_cli(monkeypatch, ["--mode", mode, "--days", "120", "--output-dir", str(tmp_path / mode),
                                     "A campaign on LinkedIn"])
        err = capsys.readouterr().err.strip()
        assert code == 1 and err == "Error: duration must be between 1 and 90 days"

    class Blueprint(NoCalls):  # a valid override is still applied, and validated
        def stream(self, *a, **k):
            from campaignforge.llm.types import StreamChunk, Usage
            yield StreamChunk(text=json.dumps(HALLUCINATED), usage=Usage())

    bp = stage_blueprint(ToolLLMClient(Blueprint(), sleep=lambda s: None), "x", duration_days=90, budget_usd=6000)
    assert (bp.duration_days, bp.total_budget_usd) == (90, 6000.0)
