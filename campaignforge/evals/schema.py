"""Golden scenarios for Pillar 6 (docs/WEEK2_PLAN.md, section 4).

One JSON file per scenario in campaignforge/evals/scenarios/, validated by GoldenScenario
(strict: an unknown or misspelt field is an error, not silently ignored).

brand_rules are plain sentences. Each is parsed with memory.parse.parse_statement, the same
deterministic parser `python -m campaignforge.memory add` uses; a sentence it does not
recognise (e.g. "Never mention pricing") becomes a `note` rule, which the writer and the critic
see as text but no code can enforce. The runner stores them in a TEMPORARY memory file per run,
never the user's own brand memory.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from campaignforge.memory.parse import parse_statement
from campaignforge.memory.rules import BrandRule
from campaignforge.schemas.blueprint import Platform

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
Category = Literal["multi_platform", "tight_budget", "brand_rule", "hallucination_trap", "input_edge"]
CATEGORIES: tuple[str, ...] = ("multi_platform", "tight_budget", "brand_rule", "hallucination_trap",
                               "input_edge")


class ScenarioError(ValueError):
    """A scenario file is missing, unreadable or invalid."""


def rules_from_statement(statement: str) -> list[BrandRule]:
    """Typed rules for one sentence. Unrecognised -> one `note` rule; a sentence the parser
    recognises but cannot read (e.g. an unlabelled colour) raises ScenarioError."""
    parsed = parse_statement(statement)
    if parsed.rules and not parsed.problems:
        return list(parsed.rules)
    if parsed.problems == ["no brand rule recognised"]:
        return [BrandRule(key="note", value=statement, statement=statement)]
    raise ScenarioError(f"brand rule {statement!r}: {'; '.join(parsed.problems)}")


class GoldenScenario(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,40}$")
    category: Category
    request: str = Field(min_length=1, max_length=2000)
    budget_usd: float | None = Field(default=None, gt=0)
    days: int | None = Field(default=None, ge=1, le=90)
    # None = the day after the run starts. A fixed date goes stale: the publish queue refuses
    # times in the past, so pin one only for a run you will do before that date.
    start_date: date | None = None
    expected_platforms: list[Platform] = Field(default_factory=list)
    # The platform the request puts most of the budget on: its scheduled spend must be the
    # strictly largest (metric split_follows_request). None = the request states no split.
    expect_top_platform: Platform | None = None
    brand_rules: list[str] = Field(default_factory=list)
    research: bool = False
    must_not_contain: list[str] = Field(default_factory=list)
    must_contain_citation: bool = True
    expect_warning: list[str] = Field(default_factory=list)
    expect_error: str | None = None
    based_on: str | None = None   # the live run (outputs\<run>) the scenario came from
    note: str = ""                # why the scenario exists, for the report reader

    @field_validator("expected_platforms")
    @classmethod
    def _unique(cls, v: list[Platform]) -> list[Platform]:
        if len(set(v)) != len(v):
            raise ValueError("expected_platforms has duplicates")
        return v

    @field_validator("must_not_contain", "expect_warning")
    @classmethod
    def _non_empty_terms(cls, v: list[str]) -> list[str]:
        if any(not t.strip() for t in v):
            raise ValueError("terms must not be empty")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> "GoldenScenario":
        if self.expect_error is None and not self.expected_platforms:
            raise ValueError("expected_platforms is required unless expect_error is set")
        if (self.budget_usd is None or self.days is None) and self.category != "input_edge":
            raise ValueError("budget_usd and days are required except for input_edge scenarios")
        if self.expect_top_platform is not None and self.expect_top_platform not in self.expected_platforms:
            raise ValueError("expect_top_platform must be one of expected_platforms")
        for statement in self.brand_rules:
            rules_from_statement(statement)  # raises on an unreadable rule
        return self

    @property
    def rules(self) -> list[BrandRule]:
        return [r for s in self.brand_rules for r in rules_from_statement(s)]

    @property
    def is_trap(self) -> bool:
        return bool(self.must_not_contain)


def load_scenario(path: Path) -> GoldenScenario:
    path = Path(path)
    try:
        scenario = GoldenScenario.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScenarioError(f"{path.name}: {exc}") from exc
    except (ValidationError, ScenarioError) as exc:
        raise ScenarioError(f"{path.name}: {exc}") from exc
    if path.stem != scenario.id:
        raise ScenarioError(f"{path.name}: file name must be the id ({scenario.id}.json)")
    return scenario


def load_scenarios(folder: Path = SCENARIO_DIR) -> list[GoldenScenario]:
    files = sorted(Path(folder).glob("*.json"))
    if not files:
        raise ScenarioError(f"no scenario files in {folder}")
    scenarios = [load_scenario(p) for p in files]
    seen: set[str] = set()
    for s in scenarios:
        if s.id in seen:
            raise ScenarioError(f"duplicate scenario id {s.id}")
        seen.add(s.id)
    return scenarios


def select(scenarios: list[GoldenScenario], spec: str) -> list[GoldenScenario]:
    """`all`, a category name, or comma-separated ids and/or categories.

    An explicit list of ids only keeps the order given (so a reduced run starts with the
    scenarios you list first); `all` and anything with a category keep the sorted file order."""
    spec = (spec or "all").strip()
    if spec == "all":
        return list(scenarios)
    wanted = [w.strip() for w in spec.split(",") if w.strip()]
    ids = {s.id for s in scenarios}
    unknown = [w for w in wanted if w not in ids and w not in CATEGORIES]
    if unknown:
        raise ScenarioError(f"unknown scenario id or category: {', '.join(unknown)}")
    if not any(w in CATEGORIES for w in wanted):
        by_id = {s.id: s for s in scenarios}
        return [by_id[w] for w in dict.fromkeys(wanted)]          # given order, duplicates once
    return [s for s in scenarios if s.id in wanted or s.category in wanted]
