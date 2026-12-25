"""Two made-up companies whose documents disagree about everything, for the workspace tests."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from campaignforge.company import cli as company_cli
from campaignforge.config import Settings
from campaignforge.memory import cli as memory_cli
from campaignforge.rag.sample_corpus import _draw
from campaignforge.rag.sample_docs import write_samples
from campaignforge.studio import cli as studio_cli
from campaignforge.tools.banner import DEFAULT_LOGO
from tests.conftest import VALID_BLUEPRINT
from tests.rag_fakes import FakeEmbedder
from tests.test_studio_revise import StudioModel


@dataclass(frozen=True)
class Brand:
    id: str
    product: str
    facts: tuple[str, ...]        # each is one sentence of handbook.pdf
    accent: str
    primary: str
    hashtags: int
    banned: str
    allowed: str
    logo: tuple[int, int, int]
    secret: str                   # in a document of type "other", whose name looks like facts
    marks: tuple[str, ...] = field(default=())   # lower case; may appear nowhere in another company

    @property
    def request(self) -> str:
        return f"Launch a 2-week lead-gen campaign for {self.product} across LinkedIn, Instagram and YouTube"


ALDER = Brand("alder", "Alder Desk",
              ("Alder Desk is a booking product for dental clinics.",
               "The Canopy plan costs 31 US dollars per user per month.", "The free trial lasts 9 days."),
              "#E0A100", "#7A1F1F", 2, "synergy", "molars", (255, 0, 0), "Pelican",
              ("alder", "canopy", "31 us dollars", "e0a100", "7a1f1f", "synergy", "molars", "pelican"))
BIRCH = Brand("birch", "Birch Till",
              ("Birch Till is a payment product for garden centres.",
               "The Thicket plan costs 87 US dollars per user per month.", "The free trial lasts 23 days."),
              "#2FBF71", "#12406B", 4, "leverage", "seedlings", (0, 0, 255), "Walrus",
              ("birch", "thicket", "87 us dollars", "2fbf71", "12406b", "leverage", "seedlings", "walrus"))
BRANDS = {b.id: b for b in (ALDER, BIRCH)}
ZENTROVA_MARKS = ("zentrova", "slack", "google sheets", "49 us dollars", "0f172a", "3b82f6", "paradigm")


class RecordingModel(StudioModel):
    """The scripted LLM; keeps every prompt it was sent, and a blueprint that names no product."""

    def __init__(self, on_call=None):
        super().__init__()
        self.blueprint, self.prompts, self.on_call = copy.deepcopy(VALID_BLUEPRINT), [], on_call

    def stream(self, prompt, *, system=None, **kwargs):
        self.prompts.append(f"{system}\n{prompt}")
        if self.on_call:
            self.on_call()
        yield from super().stream(prompt, system=system, **kwargs)


def pdf(path: Path, *pages: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _draw(path, list(pages), "Printed Handbook")
    return path


def company(*args: object) -> int:
    return company_cli.main([str(a) for a in args], embedder_factory=FakeEmbedder)


def use_model(monkeypatch, model) -> None:
    settings = Settings(_env_file=None, gemini_api_key="key")     # CAMPAIGNFORGE_LOGO keeps its default
    monkeypatch.setattr(studio_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(studio_cli, "build_tool_provider", lambda *a: model)
    monkeypatch.setattr(studio_cli, "build_embedder", lambda *a: FakeEmbedder())


def upload(folder: Path, brand: Brand) -> None:
    """The company through the real commands. Both companies use the same file names on purpose."""
    source = folder / f"originals-{brand.id}"
    pdf(source / "handbook.pdf", [brand.facts[0]], list(brand.facts[1:]))
    pdf(source / "looks.pdf",
        [f"Brand colours: the primary colour is {brand.primary} and the accent colour is {brand.accent}.",
         f"Instagram captions use at most {brand.hashtags} hashtags."])
    pdf(source / "product_notes.pdf", [f"{brand.product} includes a {brand.secret} module for every branch office."])
    Image.new("RGB", (300, 300), brand.logo).save(source / "mark.png")
    assert company("create", brand.id.capitalize()) == 0
    for name, kind in (("handbook", "facts"), ("looks", "brand"), ("product_notes", "other")):
        assert company("add-doc", brand.id, source / f"{name}.pdf", "--type", kind) == 0
    home = Path("outputs/companies") / brand.id
    (home / "docs" / "allowed_words.txt").write_text(brand.allowed, "utf-8")
    assert company("set-logo", brand.id, source / "mark.png") == 0
    assert company("ingest", brand.id) == 0
    assert memory_cli.main(["--db", str(home / "brand_memory.db"), "add", f"Never use the word '{brand.banned}'"]) == 0


def zentrova_defaults() -> None:
    """Today's default files in the working folder: what a fallback would pick up."""
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.store import HybridIndex

    write_samples(Path("data/brand_docs"))
    Path("data/brand_docs/allowed_words.txt").write_text("integration", "utf-8")
    HybridIndex.build(load_folder(Path("data/brand_docs")), FakeEmbedder()).save(Path("outputs/rag/index.npz"))
    DEFAULT_LOGO.parent.mkdir(parents=True)
    Image.new("RGB", (300, 300), (0, 255, 0)).save(DEFAULT_LOGO)
    assert memory_cli.main(["add", "Never use the word 'paradigm'"]) == 0


def run_folder(company_id: str) -> Path:
    [folder] = (Path("outputs/companies") / company_id / "runs").iterdir()
    return folder


def read_json(path: Path):
    return json.loads(path.read_text("utf-8"))
