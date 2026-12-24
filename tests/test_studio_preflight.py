"""Week 2 step 3c: edge cases from the live runs (outputs\\p2, p3, q1, q2, q6, q7, q8).

Fake LLMs only; the brand docs, index, copy checker and publish queue are the real ones.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import pytest
from pydantic import ValidationError

from campaignforge.llm.base import (LLMAuthError, LLMError, LLMPermanentError, LLMTransientError,
                                    LLMValidationError)
from campaignforge.orchestrator import CampaignError
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.rag.errors import RagError
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import cli as studio_cli
from campaignforge.studio import graph as graph_mod
from campaignforge.studio.critic import RequestedFeature, missing_features
from campaignforge.studio.graph import (MAX_ATTEMPTS, _plural, attempts_after_failure, notices_for,
                                        retryable, run_studio, with_notices)
from campaignforge.studio.preflight import (PreflightError, assumption_line, check_options, check_request,
                                            prepare_output_dir)
from campaignforge.studio.state import NodeName, RunConfig
from campaignforge.tools.banner import ImageProviderError
from tests.rag_fakes import HALLUCINATED, FakeEmbedder
from tests.test_studio_graph import (NOW, REQUEST, CountingWriter, FakeCritic, LLMClient, PublishQueue,
                                     brand, studio)  # noqa: F401  (brand is a fixture)

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
D = NodeName
P2_REQUEST = ("Target finance leaders frustrated by slow month-end approvals and too many email threads, "
              "on LinkedIn and YouTube")
P2_PAINS = ["slow month-end approvals", "too many email threads"]
P3_REQUEST = "Highlight our Slack integration and our new Salesforce integration across LinkedIn, Instagram and YouTube"
Q2_REQUEST = "Run a campaign for Zentrova Flow on TikTok and LinkedIn"


def blueprint(pains=None, platforms=("linkedin", "instagram", "youtube")):
    bp = json.loads(json.dumps(HALLUCINATED))
    if pains is not None:
        bp["target_audience"]["pain_points"] = pains
    bp["creative_briefs"] = [b for b in bp["creative_briefs"] if b["platform"] in platforms]
    share = round(100 / len(platforms), 2)
    for name in ("linkedin", "instagram", "youtube"):
        bp["channel_split"][f"{name}_pct"] = share if name in platforms else 0
    bp["channel_split"][f"{platforms[0]}_pct"] += round(100 - share * len(platforms), 2)
    return bp


class ReportingCritic(FakeCritic):
    """FakeCritic that also returns request-level findings (features, audience)."""

    def __init__(self, features=(), audience=(), **kw):
        super().__init__(**kw)
        self.features, self.audience = list(features), list(audience)

    def stream(self, prompt, **kwargs):
        text = "".join(c.text for c in super().stream(prompt, **kwargs))
        data = json.loads(text)
        data["requested_features"] = [{"feature": f, "key_term": k} for f, k in self.features]
        data["unsupported_audience"] = [{"phrase": p, "capability": c} for p, c in self.audience]
        yield StreamChunk(text=json.dumps(data), usage=Usage())


def run(tmp_path, brand, request, *, bp=None, critic=None, budget=None, days=None, grounder_cls=None,
        writer=None, max_rounds=2):
    docs, index = brand
    out = tmp_path / "out"
    writer = writer or CountingWriter(blueprint=bp or blueprint())
    critic = critic or FakeCritic()
    grounder = (grounder_cls or BrandGrounder)(index, FakeEmbedder(), docs_dir=docs, copy_mode="cited")
    deps = graph_mod.StudioDeps(
        client=ToolLLMClient(writer, sleep=lambda s: None), grounder=grounder,
        critic_llm=LLMClient(critic, max_retries=0, sleep=lambda s: None),
        queue=PublishQueue(out / "q.db", out / "banners", now=lambda: NOW),
        now=lambda: NOW, tz=NOW.tzinfo, start_date=NOW.date())
    config = RunConfig(request=request, output_dir=out, budget_usd=budget, duration_days=days,
                       max_revision_rounds=max_rounds)
    return run_studio(config, deps), out, writer, critic


# ---------- 1. pain points: implied-capability check only (p2, t5d) --------------------
def test_p2_pain_points_are_kept_in_studio_runs(tmp_path, brand):
    state, out, *_ = run(tmp_path, brand, P2_REQUEST, bp=blueprint(P2_PAINS, ("linkedin", "youtube")))
    assert state.blueprint.target_audience.pain_points == P2_PAINS
    assert "Pain points: slow month-end approvals; too many email threads" in (out / "copy_deck.md").read_text("utf-8")


def test_week1_grounder_still_screens_pain_points(brand):
    """run_campaign (Week 1) has no implied-capability check, so it keeps the claim screen."""
    docs, index = brand
    from campaignforge.llm.tool_client import ToolLLMClient
    from campaignforge.schemas.blueprint import CampaignBlueprint
    grounder = BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode="cited")
    assert grounder.screen_pain_points is True
    bp = CampaignBlueprint.model_validate(blueprint(P2_PAINS))
    clean, grounding = grounder.ground(ToolLLMClient(CountingWriter(), sleep=lambda s: None), bp, P2_REQUEST)
    assert clean.target_audience.pain_points == ["Not specified"]


def test_banned_words_still_apply_to_unscreened_pain_points(tmp_path, brand):
    from campaignforge.memory.long_term import BrandMemory
    from campaignforge.memory.rules import BrandRule
    docs, index = brand
    memory = BrandMemory(tmp_path / "m.db")
    memory.remember(BrandRule(key="banned_word", value="frustrating", statement='Never say "frustrating"'))
    grounder = BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode="cited", memory=memory,
                             screen_pain_points=False)
    from campaignforge.llm.tool_client import ToolLLMClient
    from campaignforge.schemas.blueprint import CampaignBlueprint
    bp = CampaignBlueprint.model_validate(blueprint(["frustrating approvals", "too many email threads"]))
    clean, _ = grounder.ground(ToolLLMClient(CountingWriter(), sleep=lambda s: None), bp, P2_REQUEST)
    assert clean.target_audience.pain_points == ["too many email threads"]


def test_t5d_audio_pain_point_is_still_removed(tmp_path, brand):
    pains = ["Slow turnaround times for audio localization", "slow month-end approvals"]
    critic = ReportingCritic(audience=[("Slow turnaround times for audio localization", "audio")])
    state, out, *_ = run(tmp_path, brand, "Promote Zentrova Flow's new AI voice-cloning feature on LinkedIn",
                         bp=blueprint(pains, ("linkedin",)), critic=critic)
    assert state.blueprint.target_audience.pain_points == ["slow month-end approvals"]
    assert any("pain point 'Slow turnaround times for audio localization' removed" in w for w in state.warnings)


# ---------- 2. unsupported features and platforms are named (p3, q2) -------------------
def test_p3_salesforce_is_named_and_slack_keeps_its_citation(tmp_path, brand):
    critic = ReportingCritic(features=[("Slack integration", "Slack"), ("new Salesforce integration", "Salesforce")])
    state, out, *_ = run(tmp_path, brand, P3_REQUEST, critic=critic)
    # The deterministic detector names it first; the critic's "new Salesforce integration" merges in.
    warning = "requested feature not found in brand docs: Salesforce integration"
    assert state.missing_features == ["Salesforce integration"] and warning in state.warnings
    assert state.notices.count(warning) == 1
    assert "salesforce" in state.unsupported_terms and "slack" not in state.unsupported_terms
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert deck.index("## Read first") < deck.index("## Campaign") and f"- {warning}" in deck
    assert any("Slack" in line and "[Product Fact Sheet, Page" in line for line in deck.splitlines())


@pytest.mark.parametrize("feature, key, request_text, found", [
    ("new Salesforce integration", "Salesforce", P3_REQUEST, True),
    ("Slack integration", "Slack", P3_REQUEST, False),                       # in the docs
    ("HubSpot integration", "HubSpot", P3_REQUEST, False),                   # not in the request
    ("new Salesforce integration", "HubSpot", P3_REQUEST, False),            # key term not in the feature
    ("AI voice-cloning feature", "voice cloning", "Promote the AI voice-cloning feature", True),
])
def test_missing_features_are_verified_in_code(feature, key, request_text, found):
    corpus = "Zentrova Flow is a workflow automation product. It connects to Slack and Google Sheets."
    got = missing_features(request_text, corpus, [RequestedFeature(feature=feature, key_term=key)])
    assert bool(got) is found


def test_q2_tiktok_is_named_and_ignored(tmp_path, brand):
    state, out, writer, _ = run(tmp_path, brand, Q2_REQUEST, bp=blueprint(platforms=("linkedin",)))
    warning = "unsupported platform ignored: TikTok (supported: LinkedIn, Instagram, YouTube)"
    assert warning in state.warnings and warning in state.notices
    assert f"- {warning}" in (out / "copy_deck.md").read_text("utf-8")
    assert [b.platform for b in state.blueprint.creative_briefs] == [LI]


def test_tiktok_only_request_stops_before_any_llm_call(tmp_path, brand):
    writer = CountingWriter()
    with pytest.raises(PreflightError, match="TikTok is not supported"):
        run(tmp_path, brand, "Run a campaign for Zentrova Flow on TikTok", writer=writer)
    assert writer.writer_prompts == [] and writer.writer_platforms == []


@pytest.mark.parametrize("request_text, unsupported, supported", [
    (Q2_REQUEST, ["TikTok"], True),
    ("Post it on Facebook, Tik Tok and Pinterest", ["TikTok", "Facebook", "Pinterest"], False),
    (P2_REQUEST, [], True),                                  # "email threads" is not Threads
    ("A campaign for X on YouTube", [], True),
])
def test_check_request_platforms(request_text, unsupported, supported):
    if unsupported and not supported:
        with pytest.raises(PreflightError):
            check_request(request_text)
        return
    check = check_request(request_text)
    assert check.unsupported_platforms == unsupported and check.names_supported_platform is supported


# ---------- 3. assumed budget / duration (q1) ------------------------------------------
def test_q1_assumed_budget_and_duration_come_first(tmp_path, brand):
    state, out, *_ = run(tmp_path, brand, "Launch a campaign for Zentrova Flow on LinkedIn and Instagram")
    line = ("Budget $5,000 and duration 14 days were assumed (not in your request); "
            "pass --budget/--days to set them.")
    assert state.notices[0] == line
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert deck.splitlines()[2:4] == ["## Read first", f"- {line}"]


def test_nothing_assumed_when_given_by_flag_or_request(tmp_path, brand):
    state, *_ = run(tmp_path, brand, "Launch a 2-week campaign with a $4,000 budget on LinkedIn")
    assert state.notices == []
    state, *_ = run(tmp_path / "b", brand, "Launch a campaign on LinkedIn", budget=6000, days=14)
    assert state.notices == []


@pytest.mark.parametrize("budget, days, expected", [
    (True, False, "Budget $6,000 was assumed (not in your request); pass --budget to set it."),
    (False, True, "Duration 30 days was assumed (not in your request); pass --days to set it."),
    (False, False, None),
])
def test_assumption_line(budget, days, expected):
    assert assumption_line(6000, 30, budget_assumed=budget, duration_assumed=days) == expected


def test_with_notices_puts_the_block_under_the_title():
    assert with_notices("# T\n\nbody", ["a"]) == "# T\n\n## Read first\n- a\n\nbody"
    assert with_notices("# T\n\nbody", []) == "# T\n\nbody"


# ---------- 4. input validation before any LLM call (q7, q8) ---------------------------
@pytest.fixture
def no_llm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("an LLM provider was built")
    monkeypatch.setattr(studio_cli, "build_tool_provider", boom)
    monkeypatch.setattr(studio_cli, "get_settings", boom)


@pytest.mark.parametrize("flags, message", [
    (["--days", "120"], "Error: --days must be between 1 and 90 (got 120)."),
    (["--days", "0"], "Error: --days must be between 1 and 90 (got 0)."),
    (["--budget", "0"], "Error: --budget must be more than 0 US dollars (got 0)."),
    (["--budget", "-5"], "Error: --budget must be more than 0 US dollars (got -5)."),
])
def test_bad_days_and_budget_fail_friendly_before_any_llm_call(tmp_path, capsys, no_llm, flags, message):
    code = studio_cli.main(["run", *flags, "--output-dir", str(tmp_path / "o"), "Long campaign on LinkedIn"])
    err = capsys.readouterr().err
    assert code == 2 and err.strip() == message
    assert "pydantic" not in err and not (tmp_path / "o").exists()


def test_tiktok_only_cli_exits_2_before_any_llm_call(tmp_path, capsys, no_llm):
    code = studio_cli.main(["run", "--output-dir", str(tmp_path / "o"), "Run a campaign on TikTok"])
    assert code == 2 and "TikTok is not supported" in capsys.readouterr().err


def test_overlong_request_is_one_friendly_line(tmp_path, capsys, no_llm):
    code = studio_cli.main(["run", "--output-dir", str(tmp_path / "o"), "x" * 2001])
    err = capsys.readouterr().err.strip()
    # v3: preflight names the limit before RunConfig validation (an error, never a truncation)
    assert code == 2 and err == ("Error: The request is 2,001 characters; the limit is 2,000. "
                                 "Shorten it (it was not truncated). Nothing was generated.")


def test_run_config_caps_duration_at_90(tmp_path):
    with pytest.raises(ValidationError):
        RunConfig(request="x", output_dir=tmp_path, duration_days=120)
    with pytest.raises(PreflightError):
        check_options(float("nan"), None)


@pytest.mark.parametrize("exc, expected", [
    (LLMTransientError("429 rate limited"), True),
    (TimeoutError("read timed out"), True),
    (OSError("disk full"), True),
    (RagError("index unreadable"), True),
    (ImageProviderError("image service down"), True),
    (LLMError("empty answer"), True),
    (LLMPermanentError("Gemini API error 404: model not found"), False),
    (LLMAuthError("Gemini API error 401: API key not valid"), False),
    (CampaignError("budget step failed"), False),
    (LLMValidationError("schema mismatch after repair"), False),
    (ValueError("bad value"), False),
    (KeyError("platform"), False),
    (TypeError("bad call"), False),
])
def test_retryable(exc, expected):
    assert retryable(exc) is expected


def test_a_transient_cause_wins_over_a_wrapper():
    try:
        try:
            raise LLMTransientError("503")
        except LLMTransientError as inner:
            raise ValueError("writer failed") from inner
    except ValueError as exc:
        assert retryable(exc)


def test_non_transient_designer_failure_goes_straight_to_the_placeholder():
    assert attempts_after_failure(D.DESIGNER, 0, ValueError("x")) == MAX_ATTEMPTS - 1
    assert attempts_after_failure(D.COPYWRITER, 0, ValueError("x")) == MAX_ATTEMPTS
    assert attempts_after_failure(D.COPYWRITER, 0, OSError("x")) == 1


class ValidationFailGrounder(BrandGrounder):
    """q7: a deterministic ValidationError inside the copywriter."""
    calls = 0

    def ground(self, *a, **k):
        type(self).calls += 1
        RunConfig(request="x", output_dir=".", duration_days=120)  # raises ValidationError


class TransientGrounder(BrandGrounder):
    calls = 0

    def ground(self, *a, **k):
        type(self).calls += 1
        if type(self).calls == 1:
            raise LLMTransientError("429 rate limited")
        return super().ground(*a, **k)


def test_q7_validation_error_is_not_retried(tmp_path, brand):
    ValidationFailGrounder.calls = 0
    state, out, writer, critic = run(tmp_path, brand, REQUEST, grounder_cls=ValidationFailGrounder)
    failed = [e for e in state.events if e.node == D.COPYWRITER and e.status == "failed"]
    assert ValidationFailGrounder.calls == 1 and len(failed) == 1
    assert "not retried" in failed[0].message and state.attempts["copywriter:0"] == MAX_ATTEMPTS
    assert writer.writer_platforms == [] and critic.calls == 0      # no more LLM calls
    assert state.done and "Partial campaign kit" in (out / "copy_deck.md").read_text("utf-8")


def test_transient_error_is_still_retried(tmp_path, brand):
    TransientGrounder.calls = 0
    state, *_ = run(tmp_path, brand, REQUEST, grounder_cls=TransientGrounder)
    failed = [e for e in state.events if e.node == D.COPYWRITER and e.status == "failed"]
    assert TransientGrounder.calls == 2 and len(failed) == 1 and "not retried" not in failed[0].message
    assert state.grounding.copy_mode == "cited" and state.done   # the retry was a normal try


def test_non_transient_designer_error_degrades_at_once(tmp_path, brand, monkeypatch):
    real, calls = graph_mod.stage_banners, []

    def broken(registry, bp, color, **kw):
        calls.append(registry)
        if len(calls) == 1:
            raise KeyError("missing size")
        return real(registry, bp, color, **kw)

    monkeypatch.setattr(graph_mod, "stage_banners", broken)
    state, *_ = studio(tmp_path, brand, max_rounds=0)
    assert len(calls) == 2 and calls[1] is not calls[0]           # second try = placeholder
    assert any("placeholder background after failed attempts" in w for w in state.warnings)


# ---------- 5. existing output dir (q6, t1, t4b) ----------------------------------------
def test_existing_output_dir_is_refused(tmp_path, capsys, no_llm):
    out = tmp_path / "q6"
    out.mkdir()
    (out / "state.json").write_text("{}", encoding="utf-8")
    index = tmp_path / "index.npz"   # the index check runs first and only needs the file to exist
    index.write_bytes(b"x")
    code = studio_cli.main(["run", "--output-dir", str(out), "--rag-index", str(index), "A campaign on LinkedIn"])
    assert code == 2
    assert capsys.readouterr().err.strip() == (f"Error: {out} already has a run; use a new --output-dir "
                                               "or pass --overwrite")


def test_overwrite_keeps_the_old_queue_as_a_backup(tmp_path):
    out = tmp_path / "q6"
    out.mkdir()
    (out / "state.json").write_text("{}", encoding="utf-8")
    with sqlite3.connect(out / "publish_queue.db") as db:
        db.execute("create table posts (id integer)")
        db.execute("insert into posts values (1)")
    db.close()
    notes = prepare_output_dir(out, overwrite=True, now=datetime(2026, 12, 21, 9, 30, 5))
    backup = out / "publish_queue.20261221-093005.bak.db"
    assert backup.is_file() and not (out / "publish_queue.db").exists()
    assert notes == [f"--overwrite: the old publish queue was kept as {backup.name}"]
    with sqlite3.connect(backup) as db:
        assert db.execute("select count(*) from posts").fetchone() == (1,)
    db.close()
    queue = PublishQueue(out / "publish_queue.db", out / "banners")   # a fresh, empty queue
    assert queue.list_posts() == []


def test_new_or_empty_output_dir_needs_no_overwrite(tmp_path):
    assert prepare_output_dir(tmp_path / "new", overwrite=False, now=datetime(2026, 1, 1)) == []
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "publish_queue.db").write_bytes(b"")  # Week 1 output, no studio run
    assert prepare_output_dir(tmp_path / "old", overwrite=False, now=datetime(2026, 1, 1)) == []


# ---------- 6. plural -----------------------------------------------------------------
def test_plural_in_the_plan_message(tmp_path, brand):
    assert _plural(1, "platform") == "1 platform" and _plural(3, "platform") == "3 platforms"
    state, *_ = run(tmp_path, brand, "A campaign on LinkedIn", bp=blueprint(platforms=("linkedin",)), max_rounds=0)
    plan = next(e for e in state.events if e.node == D.DIRECTOR and e.message.startswith("planned"))
    assert plan.message.endswith("for 1 platform")


def test_notices_for_without_blueprint(tmp_path):
    from campaignforge.studio.state import CampaignState
    state = CampaignState(config=RunConfig(request=Q2_REQUEST, output_dir=tmp_path))
    assert notices_for(state) == ["unsupported platform ignored: TikTok (supported: LinkedIn, Instagram, YouTube)"]
