"""Week 2 boundary: only campaignforge/studio/ may import LangGraph, LangChain or LlamaIndex.

An AST scan, so it also sees imports inside functions and never runs the modules.
"""
import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "campaignforge"
STUDIO = PACKAGE / "studio"
FORBIDDEN = ("langgraph", "langchain", "llama_index")


def forbidden_imports(source: str) -> list[str]:
    """Top-level names of forbidden modules imported by this source, by any common route."""
    found = []
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        elif isinstance(node, ast.Call):  # importlib.import_module("x") / __import__("x")
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if called in ("import_module", "__import__") and node.args and isinstance(
                    node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                names = [node.args[0].value]
        found += [n for n in names if _forbidden(n)]
    return found


def _forbidden(module: str) -> bool:
    """langgraph, langchain, llama_index and their split packages (langchain_core, ...)."""
    top = module.split(".")[0]
    return any(top == name or top.startswith(name + "_") for name in FORBIDDEN)


def week1_modules() -> list[Path]:
    return [p for p in PACKAGE.rglob("*.py") if STUDIO not in p.parents]


def test_no_week1_module_imports_an_orchestration_framework():
    offenders = {str(p.relative_to(PACKAGE)): found for p in week1_modules()
                 if (found := forbidden_imports(p.read_text(encoding="utf-8")))}
    assert offenders == {}


def test_the_scan_covers_the_week1_package():
    names = {p.relative_to(PACKAGE).as_posix() for p in week1_modules()}
    for expected in ("orchestrator.py", "rag/pipeline.py", "rag/cited_copy.py", "llm/factory.py",
                     "tools/publisher.py", "memory/long_term.py", "revise.py"):
        assert expected in names
    assert not any(n.startswith("studio/") for n in names)
    assert (STUDIO / "__init__.py").is_file()


@pytest.mark.parametrize("source", [
    "import langgraph",
    "from langgraph.graph import StateGraph",
    "import langchain_core.messages as m",
    "from llama_index.core import VectorStoreIndex",
    "def f():\n    import langgraph.graph\n",
    "import importlib\nimportlib.import_module('langchain')",
    "__import__('llama_index')",
    "import os, langgraph",
])
def test_scanner_catches_every_import_form(source):
    assert forbidden_imports(source)


@pytest.mark.parametrize("source", [
    "import json", "from .graph import route", "from campaignforge.studio import state",
    "x = 'langgraph is mentioned in a string'", "import langgraphite",
])
def test_scanner_ignores_other_imports(source):
    assert forbidden_imports(source) == []
