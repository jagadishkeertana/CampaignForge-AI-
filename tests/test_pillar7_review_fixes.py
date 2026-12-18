"""Pillar 7 review fixes: research notes survive real model formatting, long redirect links are
never miscopied, and CAMPAIGNFORGE_IMAGES is read from .env as well as the environment. Offline."""
from __future__ import annotations

import pytest

from campaignforge.config import Settings
from campaignforge.orchestrator import NO_RESULTS, _url_key, shape_research_notes

try:
    from tests.test_research_sections import Recording, run_research, search, turn
except ImportError:  # pragma: no cover
    from test_research_sections import Recording, run_research, search, turn

A, WIKI = "https://example.com/a", "https://en.wikipedia.org/wiki/Flow_(tool)"
SEEN = {_url_key(A), _url_key(WIKI)}
REDIRECT = "https://duckduckgo.com/go/v1/" + "AXKF6tUwTAPTayJw" * 18


def section(notes: str, topic: str) -> str:
    return notes.split(f"## {topic}\n", 1)[1].split("\n## ", 1)[0].strip()


@pytest.mark.parametrize("answer", [
    f"## Competitors\n- Acme ads\n  ({A})",
    f"## 1. Competitors\n- Acme ads ({A})",
    f"**Competitors and ad angles**\n- Acme ads ({A})",
    f"1. Competitors:\n* Acme ads ({A}).",
    f"### Competitors\n\n- Acme ads [source]({A})",
    f"## Competitors\n- Acme ads ({WIKI})",
])
def test_usual_model_formats_keep_the_bullet_in_its_section(answer):
    notes = shape_research_notes(answer, SEEN)
    assert "Acme ads" in section(notes, "Competitors") and notes.count(NO_RESULTS) == 2


def test_bullet_mixing_a_real_and_an_invented_link_is_dropped():
    notes = shape_research_notes(f"## Competitors\n- Acme ({A}) (https://invented.example/x)", SEEN)
    assert "Acme" not in notes and notes.count(NO_RESULTS) == 3


def test_model_sees_short_links_and_the_notes_show_the_real_url():
    seen_by_model = []

    class Model(Recording):
        def generate_turn(self, messages, tools, *, system=None):
            seen_by_model.append(repr(messages))
            return super().generate_turn(messages, tools, system=system)

    model = Model(turn("", search("ops competitors")),
                  turn("## Competitors\n- Acme ads (https://source/1)\n- Fake (https://source/9)"))
    notes = run_research(model, lambda q, n, t: [{"title": "Acme", "href": REDIRECT, "body": "b"}])
    assert "https://source/1" in seen_by_model[1] and REDIRECT not in seen_by_model[1]
    assert f"({REDIRECT})" in notes and "https://source/" not in notes and "Fake" not in notes


def test_images_setting_is_read_from_the_env_file(tmp_path, monkeypatch):
    from campaignforge.api.app import default_deps_factory
    import campaignforge.config as config_mod

    monkeypatch.delenv("CAMPAIGNFORGE_IMAGES", raising=False)
    env = tmp_path / "test.env"
    env.write_text("CAMPAIGNFORGE_IMAGES=dalle\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "get_settings", lambda: Settings(_env_file=env))
    with pytest.raises(ValueError, match="placeholder or flux, not 'dalle'"):
        default_deps_factory(tmp_path / "i.npz", tmp_path, tmp_path / "m.db")(None)
