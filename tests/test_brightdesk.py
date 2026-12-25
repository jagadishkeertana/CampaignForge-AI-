"""The fictional second company in data/sample_companies/brightdesk, next to Zentrova.

Its README's commands are run as written (fake embeddings and LLM), so they are known to work before
the live check. The writer's call to action is always rejected here, so the fallbacks are seen too.
"""
from __future__ import annotations

import re
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaignforge.memory import cli as memory_cli
from campaignforge.rag.cited_copy import CitedLine
from campaignforge.rag.pipeline import SAFE_CTAS, cta_versions
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.rubric import cta_level
from campaignforge.tools.banner import load_logo
from scripts import make_brightdesk as maker
from tests.company_fakes import (ZENTROVA_MARKS, RecordingModel, company, read_json, run_folder, use_model,
                                 zentrova_defaults)
from tests.rag_fakes import writer_reply
from tests.test_company_isolation import everything_in

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_companies" / "brightdesk"
REQUEST = "Launch a 2-week lead-gen campaign for {} across LinkedIn, Instagram and YouTube"
MARKS = ("brightdesk", "hybrid offices", "6 us dollars", "14532d", "f59e0b", "cubicle", "meeting room")


class RejectedCtas(RecordingModel):
    """A writer that always asks for a trial, which no uncited line may do."""

    def stream(self, prompt, *, system=None, **kwargs):
        for chunk in super().stream(prompt, system=system, **kwargs):
            text = chunk.text
            for row in writer_reply([])["copies"]:
                text = text.replace(f'"cta": "{row["cta"]}"', '"cta": "Start a trial"')
            yield type(chunk)(text=text, usage=chunk.usage)


def readme_commands() -> list[list[str]]:
    block = (SAMPLE / "README.md").read_text("utf-8").split("```cmd\n")[1].split("```")[0]
    return [shlex.split(line.replace("\\", "/")) for line in block.splitlines() if line]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("two")
        patch.chdir(home)
        zentrova_defaults()
        shutil.copytree(SAMPLE, home / "data/sample_companies/brightdesk")
        assert company("migrate") == 0
        for argv in readme_commands():
            assert argv[:2] == ["python", "-m"]
            run = {"campaignforge.company": lambda a: company(*a), "campaignforge.memory": memory_cli.main}[argv[2]]
            assert run(argv[3:]) == 0, argv
        models = {}
        for cid, product in (("brightdesk", "BrightDesk"), ("zentrova", "Zentrova Flow"), (None, "Zentrova Flow")):
            models[cid] = RejectedCtas()
            use_model(patch, models[cid])
            assert studio_cli.main(["run", *(["--company", cid] if cid else []), "--no-research",
                                    REQUEST.format(product)]) == 0
        yield SimpleNamespace(models=models, patch=patch)


def ctas(folder: Path) -> list[str]:
    return [b["cta"] for b in read_json(folder / "state.json")["blueprint"]["creative_briefs"]]


def grounding(world):
    args = studio_cli.parse_args(["run", "--company", "brightdesk", "x"])
    use_model(world.patch, RecordingModel())
    deps = studio_cli.make_deps(args, "cited", studio_cli.use_company(args))
    from campaignforge.schemas.blueprint import CampaignBlueprint
    from tests.conftest import VALID_BLUEPRINT
    return deps.grounder, deps.grounder.retrieve(CampaignBlueprint.model_validate(VALID_BLUEPRINT),
                                                 REQUEST.format("BrightDesk"))


def test_brightdesk_is_read_from_its_own_documents(world):
    _, found = grounding(world)
    assert {f.text for f in found.facts} == {s for page in maker.DOCS["brightdesk_fact_sheet.pdf"] for s in page}
    assert (found.rules.primary_color, found.rules.accent_color) == ("#14532D", "#F59E0B")
    assert found.rules.max_hashtags["instagram"] == 3 and found.rules.preferred_cta == "Book a call"
    assert found.rules.banned_words == {maker.BANNED_WORD}


def test_nothing_crosses_over_in_either_direction(world):
    for mine, others in (("brightdesk", ZENTROVA_MARKS), ("zentrova", MARKS)):
        text = everything_in(Path("outputs/companies") / mine) + "\n".join(world.models[mine].prompts).casefold()
        assert [m for m in others if m in text] == [], mine
    text = everything_in(Path("outputs/companies/brightdesk"))
    assert [m for m in MARKS if m not in text] == []


def test_fallback_ctas_are_neutral_with_company_and_todays_without(world):
    assert ctas(run_folder("brightdesk")) == ["Book a call about your team", "Book a call about your goals",
                                              "Book a call about your project"]
    assert "workflow" not in " ".join(ctas(run_folder("zentrova")))
    assert ctas(Path("outputs/studio")) == cta_versions("Book a demo")[:3]


def test_brightdesk_fallbacks_pass_its_own_checker(world):
    grounder, found = grounding(world)
    for cta in ctas(run_folder("brightdesk")):
        assert grounder._checker(found).check(CitedLine(text=cta), cta=True).ok and cta_level(cta) == 2
    assert not set(ctas(run_folder("brightdesk"))) & set(SAFE_CTAS.values())


def test_the_files_are_the_scripts_output_and_marked_fictional(tmp_path):
    from campaignforge.rag.ingest import read_pages
    maker.main(tmp_path)
    for name in maker.DOCS:
        assert (tmp_path / name).read_bytes() == (SAMPLE / name).read_bytes()
        assert all("FICTIONAL SAMPLE DATA" in page for page in read_pages(SAMPLE / name))
    assert load_logo(SAMPLE / "logo.png").size == (640, 160)
    assert re.search("FICTIONAL SAMPLE DATA", (SAMPLE / "README.md").read_text("utf-8"))
