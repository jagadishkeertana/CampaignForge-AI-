"""One live research step, to see why a section of the research notes is empty.

    .venv\\Scripts\\python scripts\\check_research.py outputs\\p7_live

Reuses the saved blueprint of a finished run, so it costs only the researcher's own 2-5 Gemini
calls. The product category comes from the run's grounding_report.json (verified facts and the
verbatim sources of cited lines), as in a real run. Prints the category, each search (query,
number of results, first titles, and which provider answered: Tavily or DuckDuckGo), each
code-built fallback search after an empty one, the model's raw answer and the final notes, and
saves the same text to outputs\\research_check.txt. The searcher is chosen exactly as in a real
run (tools/search.py searcher_from_settings): with TAVILY_API_KEY set, Tavily first and
DuckDuckGo as the backup; each search then uses at most 1 Tavily credit. Never prints a key.
Exit codes: 0 done, 2 the run folder or the settings are not usable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campaignforge import orchestrator  # noqa: E402
from campaignforge.schemas.blueprint import CampaignBlueprint  # noqa: E402
from campaignforge.tools.search import clean_results, searcher_from_settings  # noqa: E402

REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
OUT = ROOT / "outputs" / "research_check.txt"


def saved_category(run_dir: Path) -> orchestrator.ProductCategory | None:
    """The product category from a saved run's grounding_report.json: its facts, then the
    verbatim sources of its cited lines, then its claims. None if nothing says what it is."""
    try:
        data = json.loads((run_dir / "grounding_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    texts = [f.get("text", "") for f in data.get("facts", []) if not f.get("negated")]
    texts += [s for lines in data.get("cited_lines_by_platform", {}).values()
              for line in lines for s in line.get("sources", [])]
    texts += [c for claims in data.get("claims_by_platform", {}).values() for c in claims]
    return orchestrator.product_category(texts)


def trace_research(client, blueprint: CampaignBlueprint, searcher=None,
                   product: orchestrator.ProductCategory | None = None, settings=None) -> str:
    """Run orchestrator.research() once and return a readable trace of it. Without a
    searcher, the run's own choice is used (searcher_from_settings) and each search line says
    which provider answered it."""
    log: list[str] = [f"PRODUCT CATEGORY: {product.category if product else 'none (no verified fact)'}"]
    answered: list[str] = []
    if searcher is None:
        searcher = searcher_from_settings(settings, on_answer=lambda provider, q, n: answered.append(provider))

    def spy(query, max_results, timelimit):
        answered.clear()
        try:
            raw = searcher(query, max_results, timelimit)
        except Exception as exc:
            log.append(f"SEARCH {query!r} (timelimit={timelimit}): FAILED {type(exc).__name__}: {exc}")
            raise
        found = clean_results(raw, max_results)
        by = f" [answered by {answered[-1]}]" if answered else ""
        log.append(f"SEARCH {query!r} (timelimit={timelimit}): {len(found)} result(s){by}")
        log.extend(f"    - {r['title'][:100]}" for r in found[:5])
        return raw

    shape = orchestrator.shape_research_notes

    def spy_shape(text, *args, **kwargs):
        log.append(f"\nRAW MODEL ANSWER\n{text}")
        return shape(text, *args, **kwargs)

    orchestrator.shape_research_notes = spy_shape
    try:
        notes = orchestrator.research(client, blueprint, REQUEST, spy, product=product,
                                     trace=log.append, warn=lambda w: log.append(f"WARNING {w}"))
    finally:
        orchestrator.shape_research_notes = shape
    return "\n".join([*log, "\nFINAL NOTES", notes])


def main(argv: list[str]) -> int:
    run_dir = Path(argv[0] if argv else "outputs/p7_live")
    path = run_dir / "campaign_blueprint.json"
    try:
        blueprint = CampaignBlueprint.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Research check: cannot read {path}: {type(exc).__name__}")
        return 2
    from campaignforge.config import ConfigError, get_settings
    from campaignforge.llm.client import client_options
    from campaignforge.llm.factory import build_tool_provider
    from campaignforge.llm.tool_client import ToolLLMClient
    from campaignforge.llm.tracker import CostTracker
    try:
        settings = get_settings()
        client = ToolLLMClient(build_tool_provider(settings, None), **client_options(settings),
                               tracker=CostTracker())
    except (ConfigError, ValueError) as exc:
        print(f"Research check: settings problem: {exc}")
        return 2
    text = trace_research(client, blueprint, product=saved_category(run_dir), settings=settings)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8"))
    print(f"\nSaved to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
