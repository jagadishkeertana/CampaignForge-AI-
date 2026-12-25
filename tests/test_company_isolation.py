"""Two companies whose facts, colours, banned words and logos conflict: nothing crosses over.

Both orders are run (A then B, B then A), each with a campaign and a revision through the real
commands; only the LLM and the embeddings are fakes. Each component is checked on its own.
"""
from __future__ import annotations

import hashlib
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from campaignforge.memory.long_term import BrandMemory
from campaignforge.rag.ingest import read_pages
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.store import AppStore
from campaignforge.studio import cli as studio_cli
from campaignforge.tools.publisher import PublishQueue
from tests.company_fakes import (BRANDS, ZENTROVA_MARKS, RecordingModel, read_json, run_folder, upload, use_model,
                                 zentrova_defaults)
from tests.conftest import VALID_BLUEPRINT
from tests.test_studio_revise import CHANGE, NEW_HEADLINE

DEFAULT_FILES = ("data", "outputs/rag", "outputs/memory", "outputs/sessions", "outputs/studio")


def snapshot() -> dict[str, str]:
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for root in DEFAULT_FILES for p in sorted(Path(root).rglob("*")) if p.is_file()}


def everything_in(folder: Path) -> str:
    """All text a person or program could read in this folder, file names included."""
    text = []
    for p in sorted(folder.rglob("*")):
        text.append(p.relative_to(folder).as_posix())
        if p.suffix == ".pdf":
            text += read_pages(p)
        elif p.suffix == ".npz":
            text += [c.text for c in HybridIndex.load(p).chunks]
        elif p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                text += [n + z.read(n).decode("utf-8", "ignore") for n in z.namelist()]
        elif p.suffix == ".db":
            with sqlite3.connect(p) as db:
                text += db.iterdump()
        elif p.is_file():
            text.append(p.read_bytes().decode("utf-8", "ignore"))
    return "\n".join(text).casefold()


@pytest.fixture(scope="module", params=[("alder", "birch"), ("birch", "alder")], ids="-then-".join)
def world(request, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("workspaces")
        patch.chdir(home)
        zentrova_defaults()
        before = snapshot()
        for cid in request.param:
            upload(home, BRANDS[cid])
        models = {}
        for cid in request.param:       # the same session name in both companies
            models[cid] = RecordingModel()
            use_model(patch, models[cid])
            assert studio_cli.main(["run", "--company", cid, "--no-research", "--session", "launch",
                                    BRANDS[cid].request]) == 0
        for cid in request.param:       # interleaved: each revision runs after the other's campaign
            use_model(patch, models[cid])
            assert studio_cli.main(["revise", "--company", cid, "--session", "launch", CHANGE]) == 0
        yield SimpleNamespace(models=models, before=before, patch=patch)


@pytest.fixture(params=["alder", "birch"])
def pair(request, world):
    """(this company, the other one)."""
    mine = BRANDS[request.param]
    return mine, next(b for b in BRANDS.values() if b is not mine)


@pytest.fixture
def grounding(world, pair):
    """What the company's own grounder retrieves, without any writer."""
    args = studio_cli.parse_args(["run", "--company", pair[0].id, "x"])
    use_model(world.patch, RecordingModel())
    deps = studio_cli.make_deps(args, "cited", studio_cli.use_company(args))
    return deps.grounder.retrieve(CampaignBlueprint.model_validate(VALID_BLUEPRINT), pair[0].request)


# ---------- one test per component ---------------------------------------------------------
def test_retrieved_facts_and_citations(grounding, pair):
    mine, other = pair
    assert {f.text for f in grounding.facts} == set(mine.facts)
    assert {f.citation for f in grounding.facts} == {"[Handbook, Page 1]", "[Handbook, Page 2]"}
    assert not {f.text for f in grounding.facts} & set(other.facts)


def test_the_stored_type_overrides_the_file_name(grounding, pair):
    """handbook.pdf would be "other" by its name, product_notes.pdf would be "facts"."""
    assert grounding.facts and not any(pair[0].secret in f.text for f in grounding.facts)
    assert not any(pair[0].secret in line for line in grounding.guidance)


def test_brand_rules_from_documents(grounding, pair):
    mine, other = pair
    assert grounding.rules.max_hashtags["instagram"] == mine.hashtags != other.hashtags
    assert not grounding.rules.conflicts                     # only one company's rules were read
    assert all(line.endswith(("[Looks, Page 1]", "]")) for line in grounding.rules.applied)


def test_brand_memory(grounding, pair):
    mine, _ = pair
    rules = BrandMemory(Path("outputs/companies") / mine.id / "brand_memory.db").active()
    assert [(r.key, r.value) for r in rules] == [("banned_word", mine.banned)]
    assert grounding.rules.banned_words == {mine.banned}


def test_allowed_words(grounding, pair):
    mine, other = pair
    assert mine.allowed in grounding.vocabulary
    assert other.allowed not in grounding.vocabulary and "integration" not in grounding.vocabulary


def test_accent_and_primary_colour(grounding, pair):
    mine, _ = pair
    assert (grounding.rules.accent_color, grounding.rules.primary_color) == (mine.accent, mine.primary)
    state = read_json(run_folder(mine.id) / "state.json")
    assert (state["grounding"]["accent_color"], state["grounding"]["primary_color"]) == (mine.accent, mine.primary)
    accent = tuple(bytes.fromhex(mine.accent[1:]))
    for path in state["banners"].values():
        with Image.open(path) as image:
            assert accent in {colour for _, colour in image.convert("RGB").getcolors(2**24)}


def test_logo(pair):
    """The three logos are pure red, blue and (the default files) green squares, so the watermark in
    the top right of a banner shows whose it is."""
    mine, _ = pair
    own = mine.logo.index(255)
    state = read_json(run_folder(mine.id) / "state.json")
    assert set(state["banner_logos"].values()) == {True}
    for path in state["banners"].values():
        with Image.open(path) as image:
            w, h = image.size
            colours = image.convert("RGB").crop((w * 3 // 4, 0, w, h // 4)).getcolors(2**24)
        # the watermark is drawn slightly transparent, so not at the full 255
        seen = [sum(n for n, p in colours if p[c] > 170 and sum(p) - p[c] < 120) for c in range(3)]
        assert seen[own] > 0.8 * min(w * 0.16, h * 0.12) ** 2, (path, seen)
        assert sum(seen) == seen[own], (path, seen)


def test_sessions(pair):
    mine, _ = pair
    folder = Path("outputs/companies") / mine.id / "sessions"
    assert [p.name for p in folder.iterdir()] == ["launch.json"]
    session = read_json(folder / "launch.json")
    assert Path(session["campaign"]["output_dir"]) == run_folder(mine.id)
    assert mine.request in [t["text"] for t in session["turns"]]


def test_publish_queue(pair):
    mine, _ = pair
    folder = run_folder(mine.id)
    posts = PublishQueue(folder / "publish_queue.db", folder / "banners").list_posts()
    assert {p["platform"] for p in posts} == {"linkedin", "instagram", "youtube"}
    assert any(p["text"].startswith(NEW_HEADLINE) for p in posts)
    assert any(mine.facts[0] in p["text"] for p in posts)
    assert all(Path(p["banner_path"]).is_relative_to(folder.resolve()) for p in posts)


def test_output_folder(pair):
    """Every file the company has, PDFs, index, databases and kit.zip included."""
    mine, other = pair
    text = everything_in(Path("outputs/companies") / mine.id)
    assert [m for m in mine.marks if m not in text] == []     # the search does see such words
    assert [m for m in (*other.marks, *ZENTROVA_MARKS) if m in text] == []


def test_app_db_rows(pair):
    mine, other = pair
    store = AppStore()
    documents = store.documents(mine.id)
    assert {(d.file_name, d.doc_type) for d in documents} == {
        ("handbook.pdf", "facts"), ("looks.pdf", "brand"), ("product_notes.pdf", "other")}
    assert not {d.id for d in documents} & {d.id for d in store.documents(other.id)}
    assert store.index_sources(mine.id) == {d.file_name: d.sha256 for d in documents}
    [campaign] = store.campaigns(mine.id)
    assert (campaign.request, campaign.status) == (mine.request, "done")
    assert Path(campaign.output_dir) == run_folder(mine.id)


def test_nothing_of_another_company_is_sent_to_the_model(world, pair):
    mine, other = pair
    sent = "\n".join(world.models[mine.id].prompts).casefold()
    assert mine.facts[0].casefold() in sent and mine.banned in sent
    assert [m for m in (*other.marks, *ZENTROVA_MARKS) if m in sent] == []
    assert "clear, confident and practical" not in sent       # the sample brand's voice, in the critic's prompt


def test_the_default_files_are_untouched(world):
    assert snapshot() == world.before


# ---------- one company cannot use another's run --------------------------------------------
def test_a_run_folder_is_only_used_with_its_own_company(world, pair, capsys):
    mine, other = pair
    model = RecordingModel()
    use_model(world.patch, model)
    theirs = run_folder(other.id)
    before = {p: p.read_bytes() for p in theirs.rglob("*") if p.is_file()}
    for argv in (["revise", "--company", mine.id, "--output-dir", str(theirs), CHANGE],
                 ["revise", "--output-dir", str(theirs), CHANGE],
                 ["run", "--company", mine.id, "--overwrite", "--output-dir", str(theirs), mine.request],
                 ["run", "--company", mine.id, "--output-dir", "outputs/elsewhere", mine.request],
                 ["run", "--overwrite", "--output-dir", str(theirs), mine.request]):
        capsys.readouterr()
        assert studio_cli.main(argv) == 2, argv
        assert "Error: " in capsys.readouterr().err
    assert model.prompts == [] and {p: p.read_bytes() for p in theirs.rglob("*") if p.is_file()} == before
    assert len(AppStore().campaigns(mine.id)) == 1


def test_a_copied_session_cannot_reach_another_companys_run(world, pair, capsys):
    mine, other = pair
    folder = Path("outputs/companies") / mine.id / "sessions"
    stolen = folder / "stolen.json"
    stolen.write_bytes((Path("outputs/companies") / other.id / "sessions" / "launch.json").read_bytes())
    try:
        assert studio_cli.main(["revise", "--company", mine.id, "--session", "stolen", CHANGE]) == 1
        assert f"belongs to company '{other.id}'" in capsys.readouterr().err
    finally:
        stolen.unlink()
