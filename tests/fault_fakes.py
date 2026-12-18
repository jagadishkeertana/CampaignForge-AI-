"""Shared offline fakes for the Pillar 6 Phase B fault-injection tests (tests/test_faults_*.py).

One scripted provider plays every LLM role (blueprint, copy writer, critic). Each role has a
script: a list of actions used one per call, then the default. An action is
* None             -> the normal fake answer (FakeGemini for blueprint/writer, all-10 critic);
* an Exception     -> raised from stream() (like an SDK error the provider translated);
* a str            -> returned as the raw model text (garbage, truncated JSON, ...).
No network and no real SDK: the provider is handed to the real LLMClient / ToolLLMClient.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.studio.graph import StudioDeps, run_studio
from campaignforge.studio.state import RunConfig
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.conftest import VALID_BLUEPRINT
    from tests.rag_fakes import FakeEmbedder, FakeGemini
except ImportError:  # pragma: no cover
    from conftest import VALID_BLUEPRINT
    from rag_fakes import FakeEmbedder, FakeGemini

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
START = date(2030, 1, 2)
REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"

# Error texts as the Gemini provider writes them (llm/gemini_provider.py::_translate).
E503 = "Gemini API error 503: The model is overloaded due to high demand. Please try again later."
E429_DAILY = ("Gemini API error 429: RESOURCE_EXHAUSTED. You exceeded your current quota, "
              "please check your plan and billing details.")
E401 = "Gemini API error 401: API key not valid. Please pass a valid API key."
ETIMEOUT = "Network problem talking to Gemini (TimeoutException)"


def critic_reply(prompt: str, total: int = 10) -> str:
    """A valid critic answer for every platform the critic prompt lists."""
    data = json.loads(prompt.split("<campaign>\n")[1].split("\n</campaign>")[0])
    low = 10 - total
    rows = [{"platform": a["platform"], "brand_tone": 2, "platform_fit": 2 - min(2, low),
             "visual_text_alignment": 2, "cta_strength": 2 - min(2, max(0, low - 2)),
             "audience_relevance": 2 - min(2, max(0, low - 4)), "fixes": []}
            for a in data["assets"]]
    return json.dumps({"critiques": rows})


class ScriptedProvider(FakeGemini):
    """FakeGemini (blueprint + writer) plus a critic, each role driven by its own script."""

    name, model = "fake", "fake-model"

    def __init__(self, *, blueprint=(), writer=(), critic=(), **kw):
        super().__init__(**kw)
        self.scripts = {"blueprint": list(blueprint), "writer": list(writer), "critic": list(critic)}
        self.calls = {"blueprint": 0, "writer": 0, "critic": 0}

    @staticmethod
    def role(prompt: str, system: str | None) -> str:
        if "marketing strategist" in (system or ""):
            return "blueprint"
        if "<campaign>\n" in prompt:
            return "critic"
        return "writer"

    def stream(self, prompt, *, system=None, **kwargs):
        role = self.role(prompt, system)
        self.calls[role] += 1
        script = self.scripts[role]
        action = script.pop(0) if script else None
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, str):
            yield StreamChunk(text=action, usage=Usage())
            return
        if role == "critic":
            yield StreamChunk(text=critic_reply(prompt), usage=Usage())
            return
        yield from super().stream(prompt, system=system, **kwargs)


def build_brand(root: Path) -> tuple[Path, Path]:
    """Sample brand PDFs and a BM25+FAISS index built with the fake embedder."""
    docs, index = root / "docs", root / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def run(tmp_path: Path, brand: tuple[Path, Path], provider: ScriptedProvider, *, max_retries: int = 0,
        max_rounds: int = 2, images=None, index: Path | None = None, request: str = REQUEST,
        budget: float | None = None, days: int | None = None):
    """run_studio with the scripted provider as writer and critic. Returns (state, out)."""
    docs, default_index = brand
    out = tmp_path / "out"
    client = ToolLLMClient(provider, max_retries=max_retries, sleep=lambda s: None)
    deps = StudioDeps(
        client=client,
        grounder=BrandGrounder(index or default_index, FakeEmbedder(), docs_dir=docs, copy_mode="cited"),
        critic_llm=LLMClient(provider, max_retries=max_retries, sleep=lambda s: None),
        image_provider=images,
        queue=PublishQueue(out / "q.db", out / "banners", now=lambda: NOW),
        searcher=lambda q, n, t: [], now=lambda: NOW, tz=timezone.utc, start_date=START)
    config = RunConfig(request=request, output_dir=out, max_revision_rounds=max_rounds, do_research=False,
                       copy_mode="cited", budget_usd=budget, duration_days=days)
    return run_studio(config, deps), out


class Settings:
    """What LiveExecutor, the studio CLI and the evals startup check read from get_settings()
    (no .env is read). `keys`: providers that count as configured."""
    max_retries = 0
    default_provider = "gemini"
    keys = frozenset({"gemini", "anthropic"})

    def require_key(self, provider: str) -> str:
        from campaignforge.config import ConfigError
        if provider not in self.keys:
            raise ConfigError(f"Missing {provider.upper()}_API_KEY. Add it to your .env file.")
        return "fake-key"


def patch_live(monkeypatch, provider: ScriptedProvider) -> None:
    """Make LiveExecutor / the studio CLI build the scripted provider and the fake embedder."""
    import campaignforge.config as config_mod
    import campaignforge.llm.factory as factory
    from campaignforge.studio import cli as studio_cli
    monkeypatch.setattr(config_mod, "get_settings", lambda: Settings())
    monkeypatch.setattr(factory, "build_tool_provider", lambda settings, name=None: provider)
    monkeypatch.setattr(factory, "build_embedder", lambda settings, prov=None: FakeEmbedder())
    monkeypatch.setattr(studio_cli, "get_settings", lambda: Settings())
    monkeypatch.setattr(studio_cli, "build_tool_provider", lambda settings, name=None: provider)
    monkeypatch.setattr(studio_cli, "build_embedder", lambda settings, prov=None: FakeEmbedder())


def blueprint_json(**over) -> str:
    data = json.loads(json.dumps(VALID_BLUEPRINT))
    data.update(over)
    return json.dumps(data)
