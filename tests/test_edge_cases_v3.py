"""Fix 7 (v3): the break-point edge cases, offline with fakes, before the live break3 run.

blank / near-empty / over-long request -> exit 2 before any LLM call (an error, never a
truncation); Hindi -> a campaign in English with a deck notice saying why; "2-week" text with
--days 30 -> the option wins with a notice; only unsupported platforms -> exit 2; $1 and
$10,000,000 -> schedules that add up to the cent with no $0 or negative rows; 1 and 90 days ->
the right number of schedule days.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from campaignforge.studio import cli as studio_cli
from campaignforge.studio.preflight import (MAX_REQUEST_CHARS, MIN_REQUEST_WORDS, PreflightError, check_request,
                                            find_requested_features, request_days, request_language)
from campaignforge.tools.budget import BudgetArgs, DEFAULT_BENCHMARKS, build_schedule, cost_per_lead, platform_cents

try:
    from tests.fault_fakes import ScriptedProvider, build_brand, patch_live
except ImportError:  # pragma: no cover
    from fault_fakes import ScriptedProvider, build_brand, patch_live

REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube."
HINDI = ("Zentrova Flow के लिए LinkedIn, Instagram और YouTube पर दो सप्ताह का लीड-जनरेशन अभियान शुरू करें। "
         "लक्षित दर्शक: B2B ऑपरेशंस लीडर्स।")


# ---------- request text: blank, near-empty, too long ---------------------------------------
@pytest.mark.parametrize("text, message", [
    ("", "The request is empty"),
    ("   \t\n ", "The request is empty"),
    ("   campaign   ", "too short (1 word)"),
    ("Launch campaign", "too short (2 words)"),
    ("!!! 123 ???", "too short (0 words)"),
    ("x" * (MAX_REQUEST_CHARS + 1), "the limit is 2,000"),
])
def test_unusable_requests_are_refused(text, message):
    with pytest.raises(PreflightError, match=message.replace("(", r"\(").replace(")", r"\)")):
        check_request(text)


def test_the_limits_themselves_pass():
    assert MIN_REQUEST_WORDS == 3 and MAX_REQUEST_CHARS == 2000
    check_request("Promote Zentrova Flow")
    check_request(("Promote Zentrova Flow on LinkedIn. " * 100)[:MAX_REQUEST_CHARS])
    check_request(HINDI)                                   # Devanagari words count as words


def test_over_long_is_an_error_not_a_truncation():
    text = REQUEST + " " + "Mention the Team plan only on LinkedIn. " * 60
    with pytest.raises(PreflightError, match="it was not truncated"):
        check_request(text)


@pytest.mark.parametrize("request_text, message", [
    ("   ", "The request is empty"),
    ("campaign", "too short"),
    ("Go big " + "now " * 600, "the limit is 2,000"),
    ("Run a lead-gen campaign for Zentrova Flow on TikTok and Facebook", "not supported"),
])
def test_studio_cli_exits_2_before_any_llm_call(tmp_path, monkeypatch, capsys, request_text, message):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    code = studio_cli.main(["run", "--output-dir", str(tmp_path / "out"), request_text])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("Error:") and message in err and "Traceback" not in err
    assert sum(provider.calls.values()) == 0 and not (tmp_path / "out").exists()


# ---------- language and duration read from the request -------------------------------------
def test_language_is_read_from_the_script():
    assert request_language(HINDI) == "Hindi"
    assert request_language(REQUEST) is None
    assert request_language("Café campaign for Zentrova Flow") is None
    assert request_language("Zentrova Flow कैंपेन") is None or request_language("Zentrova Flow कैंपेन") == "Hindi"


def test_hindi_words_do_not_glue_latin_names_into_a_feature():
    found = find_requested_features(HINDI)                 # v2 found "Flow LinkedIn"
    assert all(" " not in key for _, key in found) and ("Flow", "flow") in found   # "flow": in the corpus


@pytest.mark.parametrize("text, days", [
    (REQUEST, 14), ("a one-day push", 1), ("a quarter-long campaign", 90), ("a 30 day run", 30),
    ("run it for a fortnight", 14), ("three months of posts", 90), ("no duration here", None),
])
def test_request_days(text, days):
    assert request_days(text) == days


# ---------- end to end with fakes: notices in the deck --------------------------------------
def _studio(tmp_path, monkeypatch, request, *flags):
    docs, index = build_brand(tmp_path / "brand")
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    out = tmp_path / "out"
    code = studio_cli.main(["run", "--no-research", "--docs", str(docs), "--rag-index", str(index),
                            "--output-dir", str(out), *flags, request])
    return code, out, provider


def _read_first(out: Path) -> str:
    deck = (out / "copy_deck.md").read_text("utf-8")
    return deck.split("## Read first", 1)[1].split("\n## ", 1)[0] if "## Read first" in deck else ""


def _schedule(out: Path) -> list[dict]:
    return list(csv.DictReader((out / "schedule.csv").open(encoding="utf-8")))


def test_hindi_request_gives_a_campaign_with_a_language_notice(tmp_path, monkeypatch):
    code, out, provider = _studio(tmp_path, monkeypatch, HINDI, "--budget", "4000", "--days", "14")
    assert code in (0, 3) and (out / "copy_deck.md").exists()
    notes = _read_first(out)
    assert "Your request is in Hindi; the copy is written in English" in notes
    assert "requested feature not found" not in notes            # no "Flow LinkedIn" false feature
    assert any("Write every line in English" in p for p in provider.writer_prompts)


def test_days_flag_wins_over_the_request_text_with_a_notice(tmp_path, monkeypatch):
    code, out, _ = _studio(tmp_path, monkeypatch, REQUEST, "--budget", "3000", "--days", "30")
    assert "--days 30 was used; your request says 14 days. The option wins." in _read_first(out)
    assert sorted({int(r["day"]) for r in _schedule(out)}) == list(range(1, 31))


def test_matching_days_flag_gives_no_notice(tmp_path, monkeypatch):
    code, out, _ = _studio(tmp_path, monkeypatch, REQUEST, "--budget", "3000", "--days", "14")
    assert "The option wins" not in _read_first(out)


# ---------- schedules: $1 to $10M, 1 to 90 days ---------------------------------------------
def _rows(budget, days):
    args = BudgetArgs(total_budget_usd=budget, duration_days=days)
    costs = {p: cost_per_lead(b, None) for p, b in DEFAULT_BENCHMARKS.items()}
    split = {"linkedin": 70.0, "instagram": 25.0, "youtube": 5.0}
    return build_schedule(args, split, DEFAULT_BENCHMARKS, costs)


@pytest.mark.parametrize("budget, days", [(1, 14), (1, 1), (10_000_000, 14), (10_000_000, 90),
                                          (1234.57, 14), (9000, 90), (600, 1), (2.70, 90)])
def test_schedule_adds_up_to_the_cent_with_no_zero_or_negative_rows(budget, days):
    rows = _rows(budget, days)
    cents = [round(r["spend_usd"] * 100) for r in rows]
    assert sum(cents) == round(budget * 100)
    assert min(cents) >= 1
    assert sorted({r["day"] for r in rows}) == list(range(1, days + 1))
    assert len(rows) == 3 * days


def test_under_a_cent_per_platform_day_leaves_out_zero_rows_and_still_adds_up():
    rows = _rows(1, 90)                                   # 100 cents for 270 platform-days
    cents = [round(r["spend_usd"] * 100) for r in rows]
    assert sum(cents) == 100 and min(cents) >= 1 and len(rows) < 270


def test_the_one_cent_floor_applies_only_to_tiny_budgets():
    split = {"linkedin": 70.0, "instagram": 25.0, "youtube": 5.0}
    assert platform_cents(100, split, 14) == ({"linkedin": 55, "instagram": 28, "youtube": 17}, True)   # 14 each + 58 by weight
    totals, floored = platform_cents(300_000, split, 14)
    assert not floored and totals == {"linkedin": 210_000, "instagram": 75_000, "youtube": 15_000}


@pytest.mark.parametrize("days", [1, 90])
def test_one_and_ninety_days_give_that_many_schedule_days(tmp_path, monkeypatch, days):
    request = "Launch a lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube."
    code, out, _ = _studio(tmp_path, monkeypatch, request, "--budget", "9000", "--days", str(days))
    rows = _schedule(out)
    assert sorted({int(r["day"]) for r in rows}) == list(range(1, days + 1))
    assert round(sum(float(r["spend_usd"]) for r in rows), 2) == 9000.00
