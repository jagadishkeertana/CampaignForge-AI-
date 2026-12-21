"""Phase B fix 2: why the loop did not help on tb-realloc-linkedin, as a regression test.

v3 evidence (outputs\\v3\\tb-realloc-linkedin\\loop\\r1-r3\\state.json): every loop repeat used 2
rounds; Instagram went 6 -> 5 -> 5 in r1. The critic asked for lines the writer may not write
(product names, claim words, numbers); the writer followed them, CopyChecker dropped the lines,
the template came back ("See what fits your team.") and the critic asked again. Across all v3
loop revisions, those whose fixes held such a suggestion passed afterwards 49% of the time (mean
score change +0.89, 13 of 55 worse) against 60% (+1.60, 7 of 47 worse) with clean fixes;
tight_budget 20% against 46%. No tight_budget critique failed budget_math or mentioned the budget.

The fixes below are the critic's own words from those runs.
"""
from __future__ import annotations

import pytest

from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import CRITIC_SYSTEM, vet_fixes

try:
    from tests.test_critic import make_state
    from tests.test_phase_b_cta import checker  # noqa: F401  (module-scoped fixture)
except ImportError:  # pragma: no cover
    from test_critic import make_state
    from test_phase_b_cta import checker  # noqa: F401

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE

# (platform, fix, rejected text the writer must never receive)
REJECTED = [
    (LI, 'Change the CTA to "Book a 15-minute workflow demo"', "15-minute"),
    (IG, 'Change the headline to "Operations teams, automate your workflows with Zentrova Flow"', "Zentrova"),
    (YT, 'Change the description to "Book a demo to see Zentrova Flow in action."', "Zentrova"),
    (IG, 'Change the headline to "Simplify operations for teams".', "Simplify"),
    (IG, 'Replace the headline with "Stop chasing missing updates in spreadsheets and Slack".', "Slack"),
    (IG, "Replace the headline with 'Streamline your operations team workflows'", "Streamline"),
    (IG, "Replace the description with a line about connecting Slack and Google Sheets.", "Slack"),
    (YT, "Replace the description with a line about automating daily work.", "automating"),
    (LI, 'Replace the description with "Learn how Zentrova Flow connects to Slack and Google Sheets."', "Zentrova"),
    (IG, 'Replace the headline with "Manage operations with Zentrova Flow"', "Zentrova"),
    (YT, 'Replace the headline with "Automate team workflows with Zentrova Flow"', "Zentrova"),
    (IG, 'Replace the description with "See how Zentrova Flow helps operations teams."', "Zentrova"),
    (YT, 'Replace the description with "See how workflow automation helps operations teams."', "automation"),
]
KEPT = [
    (IG, 'Replace the headline with "Operations teams, stop chasing status updates"'),
    (YT, 'Replace the hook with "Are manual workflows slowing down your B2B operations team?".'),
    (IG, 'Replace the description with "Explore workflow options for operations teams."'),
    (IG, "Avoid 'tracking' in uncited instagram lines (the cited-copy checker dropped lines using them)."),
    (YT, "Replace the youtube description 'See what fits your team.' with a specific line for Operations Leaders, "
         "without 'improve'."),
    (IG, "Replace the description with a line about approvals."),
    (LI, "Add a line citing the approval fact about approval requests."),
]


@pytest.mark.parametrize("platform, fix, bad", REJECTED)
def test_v3_suggestions_the_writer_could_not_follow_are_dropped(tmp_path, checker, platform, fix, bad):
    kept, notes = vet_fixes([fix], make_state(tmp_path), platform, checker)
    assert len(notes) == 1 and platform.value in notes[0] and "fails the copy checks" in notes[0]
    assert bad.casefold() in notes[0].casefold()   # the warning records the rejected text
    suggestion = notes[0].split(" '", 1)[1].split("' dropped", 1)[0]
    # The rejected suggestion never reaches the writer; the rewrite may name the word the checker
    # blocked, as the existing "Avoid 'hours' in uncited lines" fixes do.
    assert len(kept) == 1 and suggestion not in kept[0]
    assert kept[0].startswith(("Rewrite the", "Make the"))


@pytest.mark.parametrize("platform, fix", KEPT)
def test_followable_fixes_and_references_reach_the_writer_unchanged(tmp_path, checker, platform, fix):
    assert vet_fixes([fix], make_state(tmp_path), platform, checker) == ([fix], [])


def test_rewrites_are_not_repeated_for_one_field(tmp_path, checker):
    fixes = ['Change the headline to "Manage operations with Zentrova Flow"',
             'Change the headline to "Simplify operations for teams"']
    kept, notes = vet_fixes(fixes, make_state(tmp_path), IG, checker)
    assert len(notes) == 2 and len(kept) == 1


def test_critic_prompt_states_the_writer_rules_for_suggestions():
    text = " ".join(CRITIC_SYSTEM.split())
    assert "follows the writer's rules for uncited lines" in text
    for word in ("product or integration name", "number", "trial", "claim word", "blocked_words",
                 "drops one that breaks a rule"):
        assert word in text
