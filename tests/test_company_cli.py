"""python -m campaignforge.company and `studio run --company`: uploads, migrate and no fallbacks."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from campaignforge.company.uploads import MAX_PDF_BYTES, CompanyError, safe_file_name
from campaignforge.company.workspace import make_id
from campaignforge.rag import pipeline
from campaignforge.rag.facts import doc_kind
from campaignforge.rag.ingest import Chunk, doc_name_from_path
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.store import AppStore
from campaignforge.studio import cli as studio_cli
from campaignforge.studio import critic
from tests.company_fakes import (ALDER, BIRCH, ZENTROVA_MARKS, RecordingModel, company, pdf, read_json, run_folder,
                                 upload, use_model, zentrova_defaults)

ROOT = Path(__file__).resolve().parents[1]
REQUEST = "Launch a 2-week lead-gen campaign for Cedar Loft across LinkedIn, Instagram and YouTube"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def cedar(home):
    assert company("create", "Cedar", "Loft") == 0
    return Path("outputs/companies/cedar-loft")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return write_corpus(tmp_path_factory.mktemp("corpus"))


def studio(*args) -> int:
    return studio_cli.main(["run", "--company", "cedar-loft", "--no-research", *args, REQUEST])


def docs(cid="cedar-loft"):
    return AppStore().documents(cid)


# ---------- companies ------------------------------------------------------------------------
def test_create_and_list(home, capsys):
    assert company("create", "Café", "Noir") == 0 and company("create", "Cafe-Noir") == 0
    assert [c.id for c in AppStore().companies()] == ["cafe-noir", "cafe-noir-2"]
    assert company("create", "CAFE-noir") == 1                     # the same name again
    assert "already exists" in capsys.readouterr().err
    assert company("list") == 0
    assert "cafe-noir-2" in capsys.readouterr().out


@pytest.mark.parametrize("name, expected", [("../../etc", "etc"), ("CON", "company-con"), ("日本", "company"),
                                            ("A" * 90, "a" * 40)])
def test_ids_are_safe(name, expected):
    assert make_id(name, set()) == expected


def test_an_unknown_company_is_refused(home, capsys):
    for bad in ("nobody", "../x"):
        assert company("docs", bad) == 1
        assert "no company" in capsys.readouterr().err


# ---------- uploads --------------------------------------------------------------------------
def test_a_pdf_is_copied_and_recorded(cedar, home, corpus, capsys):
    source = corpus["product_faq.pdf"]
    assert company("add-doc", "cedar-loft", source, "--type", "brand") == 0
    [d] = docs()
    assert (d.file_name, d.doc_name, d.doc_type) == ("product_faq.pdf", "Product Faq", "brand")
    assert d.sha256 == hashlib.sha256(source.read_bytes()).hexdigest() and d.pages == 3
    assert (cedar / "docs" / d.file_name).read_bytes() == source.read_bytes()
    assert company("docs", "cedar-loft") == 0
    assert "not indexed" in capsys.readouterr().out


@pytest.mark.parametrize("make, message", [
    (lambda c, t: t / "gone.pdf", "file not found"),
    (lambda c, t: _bytes(t / "empty.pdf", b""), "is empty"),
    (lambda c, t: _bytes(t / "page.pdf", b"<html>%PDF-1.7</html>"), "not a PDF"),
    (lambda c, t: _bytes(t / "word.pdf", b"PK\x03\x04 a docx with a new name"), "not a PDF"),
    (lambda c, t: _copy(c["product_faq.pdf"], t / "faq.txt"), "only PDFs"),
    (lambda c, t: _bytes(t / "huge.pdf", b"%PDF-" + b"0" * MAX_PDF_BYTES), "over the 20 MB limit"),
    (lambda c, t: c["corrupt_upload.pdf"], "could not read PDF"),
    (lambda c, t: c["locked_pricing.pdf"], "password-protected"),
    (lambda c, t: c["scanned_brochure.pdf"], "Scanned PDFs are not supported (there is no OCR)"),
    (lambda c, t: _copy(c["product_faq.pdf"], t / "日本.pdf"), "rename the file"),
])
def test_a_bad_upload_leaves_nothing_behind(cedar, home, corpus, capsys, make, message):
    assert company("add-doc", "cedar-loft", make(corpus, home), "--type", "facts") == 1
    assert message in capsys.readouterr().err
    assert docs() == [] and list((cedar / "docs").iterdir()) == []


def _bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _copy(source: Path, target: Path) -> Path:
    shutil.copyfile(source, target)
    return target


def test_duplicates_are_refused_by_content_and_by_cited_name(cedar, home, corpus, capsys):
    assert company("add-doc", "cedar-loft", corpus["product_faq.pdf"], "--type", "facts") == 0
    same = _copy(corpus["product_faq.pdf"], home / "other name.pdf")
    assert company("add-doc", "cedar-loft", same, "--type", "brand") == 1
    assert "already here as product_faq.pdf" in capsys.readouterr().err
    clash = _copy(corpus["pricing_sheet.pdf"], home / "Product-FAQ.pdf")      # also cited as "Product FAQ"
    assert company("add-doc", "cedar-loft", clash, "--type", "facts") == 1
    assert "would be cited as" in capsys.readouterr().err
    assert len(docs()) == 1


@pytest.mark.parametrize("name, safe", [
    ("..\\..\\evil.pdf", "evil.pdf"), ("../../evil.PDF", "evil.pdf"), ("a[1], Page 9.pdf", "a_1_ Page 9.pdf"),
    ("CON.pdf", "doc_CON.pdf"), ("résumé 2026.pdf", "resume 2026.pdf"), ("a" * 300 + ".pdf", "a" * 80 + ".pdf"),
    ("x.pdf.exe.pdf", "x_pdf_exe.pdf"), ("a:b|c?.pdf", "a_b_c.pdf"),
])
def test_safe_file_names(name, safe):
    assert safe_file_name(name) == safe


def test_a_name_with_nothing_usable_is_refused():
    with pytest.raises(CompanyError):
        safe_file_name("[](),.pdf")


def test_remove_doc_by_number_or_name_deletes_only_the_copy(cedar, home, corpus, capsys):
    for name in ("product_faq.pdf", "pricing_sheet.pdf"):
        assert company("add-doc", "cedar-loft", corpus[name], "--type", "facts") == 0
    assert company("remove-doc", "cedar-loft", docs()[0].id) == 0
    assert company("remove-doc", "cedar-loft", "PRICING_sheet.pdf") == 0
    assert docs() == [] and list((cedar / "docs").iterdir()) == []
    assert corpus["product_faq.pdf"].is_file() and corpus["pricing_sheet.pdf"].is_file()
    assert company("remove-doc", "cedar-loft", "product_faq.pdf") == 1
    assert "has no document" in capsys.readouterr().err


def test_a_document_of_another_company_cannot_be_removed(cedar, home, corpus):
    assert company("create", "Other") == 0
    assert company("add-doc", "other", corpus["product_faq.pdf"], "--type", "facts") == 0
    assert company("remove-doc", "cedar-loft", docs("other")[0].id) == 1
    assert len(docs("other")) == 1


# ---------- logos ----------------------------------------------------------------------------
def test_set_logo_goes_by_the_first_bytes(cedar, home, capsys):
    red = Image.new("RGB", (40, 40), (255, 0, 0))
    red.save(home / "a.png")
    red.save(home / "really_a_jpeg.png", format="JPEG")
    red.save(home / "b.gif")
    _bytes(home / "fake.png", b"%PDF-1.4")
    _bytes(home / "cut.png", (home / "a.png").read_bytes()[:40])
    assert company("set-logo", "cedar-loft", home / "a.png") == 0
    assert (cedar / "logo.png").read_bytes() == (home / "a.png").read_bytes()
    for bad, message in (("b.gif", "not a PNG or JPEG"), ("fake.png", "not a PNG or JPEG"), ("cut.png", "damaged")):
        assert company("set-logo", "cedar-loft", home / bad) == 1
        assert message in capsys.readouterr().err
    assert (cedar / "logo.png").is_file()                                # a refused file changes nothing
    assert company("set-logo", "cedar-loft", home / "really_a_jpeg.png") == 0
    assert sorted(p.name for p in cedar.glob("logo*")) == ["logo.jpg"]    # one logo, under its real type


# ---------- before a run: nothing is generated without a current index ------------------------
def test_a_run_needs_documents_and_a_current_index(cedar, home, corpus, monkeypatch, capsys):
    model = RecordingModel()
    use_model(monkeypatch, model)

    def refused(message):
        capsys.readouterr()
        assert studio() == 2
        assert message in capsys.readouterr().err
        assert model.prompts == [] and AppStore().campaigns("cedar-loft") == []

    refused("has no documents")
    assert company("add-doc", "cedar-loft", corpus["product_faq.pdf"], "--type", "facts") == 0
    refused("not indexed yet")
    assert company("ingest", "cedar-loft") == 0
    assert company("add-doc", "cedar-loft", corpus["pricing_sheet.pdf"], "--type", "facts") == 0
    refused("out of date (added: pricing_sheet.pdf)")
    assert company("remove-doc", "cedar-loft", "pricing_sheet.pdf") == 0
    copy = cedar / "docs" / "product_faq.pdf"
    original = copy.read_bytes()
    copy.write_bytes(corpus["pricing_sheet.pdf"].read_bytes())             # changed behind our back
    refused("out of date (changed: product_faq.pdf)")
    copy.write_bytes(original)
    assert studio() == 0                                                   # the same hashes: current again


def test_ingest_reports_a_missing_file(cedar, corpus, capsys):
    assert company("ingest", "cedar-loft") == 1
    assert "has no documents" in capsys.readouterr().err
    assert company("add-doc", "cedar-loft", corpus["product_faq.pdf"], "--type", "facts") == 0
    (cedar / "docs" / "product_faq.pdf").unlink()
    assert company("ingest", "cedar-loft") == 1
    assert "missing from" in capsys.readouterr().err


# ---------- no silent fallback ----------------------------------------------------------------
def test_no_facts_no_logo_no_colour_means_none_and_never_zentrovas(home, monkeypatch, capsys):
    zentrova_defaults()
    assert company("create", "Cedar Loft") == 0
    voice = pdf(home / "voice.pdf", ["The brand voice is warm and patient with every reader."])
    assert company("add-doc", "cedar-loft", voice, "--type", "brand") == 0
    assert company("ingest", "cedar-loft") == 0
    assert "will have no product claims" in capsys.readouterr().out
    model = RecordingModel()
    use_model(monkeypatch, model)
    assert studio() == 0
    out = capsys.readouterr().out
    assert "has no logo" in out and "No facts documents are indexed" in out and "No brand colour" in out
    folder = run_folder("cedar-loft")
    state = read_json(folder / "state.json")
    assert state["grounding"]["facts"] == [] and not any(state["grounding"]["claims_by_platform"].values())
    assert not any(state["grounding"]["cited_lines_by_platform"].values())
    assert set(state["banner_logos"].values()) == {False}
    slate = tuple(bytes.fromhex(studio_cli.COMPANY_FALLBACK_COLOR[1:]))
    for path in state["banners"].values():
        with Image.open(path) as image:
            colours = {c for _, c in image.convert("RGB").getcolors(2**24)}
        assert slate in colours and (0x3B, 0x82, 0xF6) not in colours
    text = ((folder / "copy_deck.md").read_text("utf-8") + json.dumps(state) + "\n".join(model.prompts)).casefold()
    assert [m for m in ZENTROVA_MARKS if m in text] == []


def test_the_neutral_colour_also_holds_in_a_revision(home, monkeypatch):
    assert company("create", "Cedar Loft") == 0
    voice = pdf(home / "voice.pdf", ["The brand voice is warm and patient with every reader."])
    assert company("add-doc", "cedar-loft", voice, "--type", "brand") == 0 and company("ingest", "cedar-loft") == 0
    use_model(monkeypatch, RecordingModel())
    assert studio("--session", "s") == 0
    assert studio_cli.main(["revise", "--company", "cedar-loft", "--session", "s",
                            "Make the LinkedIn tone more executive and regenerate the banner"]) == 0
    path = read_json(run_folder("cedar-loft") / "state.json")["banners"]["linkedin"]
    with Image.open(path) as image:
        colours = {c for _, c in image.convert("RGB").getcolors(2**24)}
    assert (0x47, 0x55, 0x69) in colours and (0x3B, 0x82, 0xF6) not in colours


def test_without_company_the_defaults_are_todays(monkeypatch):
    args = studio_cli.parse_args(["run", "x"])
    assert (args.docs, args.rag_index) == (Path("data/brand_docs"), Path("outputs/rag/index.npz"))
    assert (args.memory, args.sessions_dir) == (Path("outputs/memory/brand_memory.db"), Path("outputs/sessions"))
    assert args.logo is None and args.output_dir == Path("outputs/studio")
    use_model(monkeypatch, RecordingModel())
    deps = studio_cli.make_deps(args, "cited", studio_cli.use_company(args))
    assert deps.brand_color == "#3B82F6" and deps.fallback_color is None
    assert deps.critic_system is critic.CRITIC_SYSTEM and deps.logo_path.name == "logo.png"
    assert deps.grounder._doc_types == {}


def test_without_company_no_app_db_is_made(home, monkeypatch):
    zentrova_defaults()
    use_model(monkeypatch, RecordingModel())
    assert studio_cli.main(["run", "--no-research", REQUEST]) == 0
    assert not Path("outputs/app.db").exists() and not Path("outputs/companies").exists()


@pytest.mark.parametrize("option", ["--docs", "--rag-index", "--memory", "--sessions-dir", "--logo"])
def test_company_refuses_other_paths(home, option, capsys):
    with pytest.raises(SystemExit) as stop:
        studio_cli.main(["run", "--company", "cedar-loft", option, "x", REQUEST])
    assert stop.value.code == 2 and option in capsys.readouterr().err


# ---------- the campaign row ------------------------------------------------------------------
@pytest.fixture
def ready(cedar, corpus):
    assert company("add-doc", "cedar-loft", corpus["product_fact_sheet.pdf"], "--type", "facts") == 0
    assert company("ingest", "cedar-loft") == 0
    return cedar


def rows() -> list[str]:
    return [c.status for c in AppStore().campaigns("cedar-loft")]


def test_the_row_exists_before_the_first_llm_call(ready, monkeypatch):
    seen = []
    use_model(monkeypatch, RecordingModel(on_call=lambda: seen.append(rows())))
    assert studio() == 0
    assert seen and all(s == ["running"] for s in seen) and rows() == ["done"]
    [campaign] = AppStore().campaigns("cedar-loft")
    assert Path(campaign.output_dir) == run_folder("cedar-loft") and campaign.request == REQUEST


def test_a_run_that_stops_is_failed_and_an_incomplete_kit_is_partial(ready, monkeypatch):
    def interrupt():
        raise KeyboardInterrupt
    use_model(monkeypatch, RecordingModel(on_call=interrupt))
    with pytest.raises(KeyboardInterrupt):
        studio()
    use_model(monkeypatch, RecordingModel())
    monkeypatch.setattr(studio_cli, "incomplete_stages", lambda state: ["banners"])
    assert studio() == 1
    assert rows() == ["failed", "partial"]


@pytest.mark.parametrize("when", ["before", "at the insert"])
def test_no_app_db_no_llm_call(ready, monkeypatch, capsys, when):
    model = RecordingModel()
    use_model(monkeypatch, model)
    if when == "before":
        Path("outputs/app.db").write_bytes(b"damaged" * 1000)
    else:
        def refuse(*a):
            from campaignforge.store import StoreError
            raise StoreError("cannot use app.db (disk full)")
        monkeypatch.setattr(AppStore, "add_campaign", refuse)
    assert studio() in (1, 2)
    assert "cannot use" in capsys.readouterr().err and model.prompts == []


# ---------- migrate ---------------------------------------------------------------------------
def test_migrate_copies_and_changes_nothing(home, monkeypatch, capsys):
    zentrova_defaults()
    before = {p: p.read_bytes() for p in Path(".").rglob("*") if p.is_file()}
    assert company("migrate") == 0
    out = capsys.readouterr().out
    assert "brand rules were NOT copied" in out
    assert ('python -m campaignforge.memory --db outputs' in out) and "add \"Never use the word 'synergy'\"" in out
    assert {p: p.read_bytes() for p in before} == before
    folder = Path("outputs/companies/zentrova")
    assert {d.file_name: d.doc_type for d in docs("zentrova")} == {
        p.name: doc_kind(doc_name_from_path(p)) for p in Path("data/brand_docs").glob("*.pdf")}
    assert (folder / "docs/allowed_words.txt").read_text("utf-8") == "integration"
    assert (folder / "logo.png").is_file() and not (folder / "brand_memory.db").exists()
    use_model(monkeypatch, RecordingModel())             # ready at once: the index came with it
    request = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
    assert studio_cli.main(["run", "--company", "zentrova", "--no-research", request]) == 0
    state = read_json(run_folder("zentrova") / "state.json")
    assert state["grounding"]["accent_color"] == "#3B82F6"      # named by the documents, so no fallback
    assert "neutral" not in " ".join(state["warnings"])
    capsys.readouterr()
    assert company("migrate") == 1
    assert "already exists" in capsys.readouterr().err


def test_the_printed_rule_command_works(home, capsys):
    zentrova_defaults()
    assert company("migrate") == 0
    from campaignforge.memory import cli as memory_cli
    line = next(x for x in capsys.readouterr().out.splitlines() if "campaignforge.memory" in x)
    db, statement = line.split("--db ")[1].split(" add ")
    assert memory_cli.main(["--db", db, "add", statement.strip('"')]) == 0


def test_migrate_does_not_copy_an_index_of_other_documents(home, capsys):
    zentrova_defaults()
    pdf(Path("data/brand_docs/extra_facts.pdf"), ["Zentrova Flow has a calendar view for team leads."])
    assert company("migrate") == 0
    assert "ingest zentrova" in capsys.readouterr().out
    assert not Path("outputs/companies/zentrova/rag/index.npz").exists()


def test_a_failed_migration_leaves_no_half_company(home, corpus, capsys):
    zentrova_defaults()
    _copy(corpus["scanned_brochure.pdf"], Path("data/brand_docs/zz_scan.pdf"))
    assert company("migrate") == 1
    assert "zz_scan.pdf" in capsys.readouterr().err
    assert AppStore().companies() == [] and not Path("outputs/companies/zentrova").exists()


# ---------- stored types and prompts -----------------------------------------------------------
def test_a_document_without_a_stored_type_uses_the_file_name_rules():
    from campaignforge.rag.facts import chunk_kind
    assert chunk_kind(Chunk("1", "Product Fact Sheet", 1, "x")) == "facts"
    assert chunk_kind(Chunk("1", "Product Fact Sheet", 1, "x", kind="other")) == "other"


def test_the_index_file_does_not_store_the_type(home):
    upload(home, ALDER)
    import numpy as np
    with np.load("outputs/companies/alder/rag/index.npz") as data:
        assert '"kind"' not in str(data["meta"])


def test_no_prompt_holds_a_sample_product_fact():
    from campaignforge import blueprint_generator, campaign_agent, orchestrator, revise
    from campaignforge.evals import judge
    from campaignforge.memory import parse, short_term
    from campaignforge.schemas.blueprint import CampaignBlueprint
    from campaignforge.studio import formats
    prompts = " ".join([
        blueprint_generator.SYSTEM_PROMPT, campaign_agent.AGENT_SYSTEM, orchestrator.RESEARCH_SYSTEM, revise.PLAN_SYSTEM,
        parse.EXTRACT_SYSTEM, short_term.SUMMARY_SYSTEM, judge.JUDGE_SYSTEM, pipeline.WRITER_SYSTEM,
        pipeline.WRITER_SYSTEM_CITED, critic.CRITIC_SYSTEM, critic.COMPANY_CRITIC_SYSTEM, formats.COPY_GUIDANCE,
        *formats.FORMAT_GUIDANCE.values(), json.dumps(CampaignBlueprint.model_json_schema())]).casefold()
    prompts = " ".join(prompts.split())
    assert [w for w in (*ZENTROVA_MARKS, "team plan", "49 us", "14-day", "on-premise") if w in prompts] == []
    assert "<price> per user per month" in prompts
    assert "clear, confident and practical" not in critic.COMPANY_CRITIC_SYSTEM
    assert "emoji on LinkedIn" not in critic.COMPANY_CRITIC_SYSTEM


def test_it_is_documented():
    text = (ROOT / "README.md").read_text("utf-8")
    assert "campaignforge.company" in text and "publish queue" in text and "--company" in text
