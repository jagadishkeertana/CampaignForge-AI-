"""Where one company's files live: outputs/companies/<company_id>/.

The company id is turned into paths here and nowhere else, and only a checked id becomes a path,
so "../other" can never name another company's folder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

OUTPUTS = Path("outputs")
COMPANIES_DIR = "companies"
DB_NAME = "app.db"
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
_RESERVED = re.compile(r"con|prn|aux|nul|com\d|lpt\d")   # Windows device names
LOGO_NAMES = ("logo.png", "logo.jpg")


def valid_company_id(company_id: str) -> bool:
    return bool(_ID.fullmatch(company_id)) and not _RESERVED.fullmatch(company_id)


@dataclass(frozen=True)
class CompanyPaths:
    """Every path of one company. `root` is the outputs folder that also holds app.db."""
    root: Path
    company_id: str

    def __post_init__(self) -> None:
        if not valid_company_id(self.company_id):
            raise ValueError(f"not a company id: {self.company_id!r}")

    @property
    def folder(self) -> Path:
        return self.root / COMPANIES_DIR / self.company_id

    @property
    def docs(self) -> Path:
        return self.folder / "docs"

    @property
    def index(self) -> Path:
        return self.folder / "rag" / "index.npz"

    @property
    def memory(self) -> Path:
        return self.folder / "brand_memory.db"

    @property
    def sessions(self) -> Path:
        return self.folder / "sessions"

    @property
    def runs(self) -> Path:
        return self.folder / "runs"

    @property
    def logo(self) -> Path | None:
        """The company's own logo, or None: never another company's and never the default one."""
        return next((self.folder / n for n in LOGO_NAMES if (self.folder / n).is_file()), None)

    def is_run_folder(self, path: Path) -> bool:
        """True for a folder directly inside this company's runs/."""
        return Path(path).resolve().parent == self.runs.resolve()

    def create(self) -> None:
        for folder in (self.docs, self.index.parent, self.sessions, self.runs):
            folder.mkdir(parents=True, exist_ok=True)


def company_of(path: Path, root: Path = OUTPUTS) -> str | None:
    """The id of the company whose folder holds `path`, or None when it is in no company folder."""
    companies = (Path(root) / COMPANIES_DIR).resolve()
    resolved = Path(path).resolve()
    if resolved == companies or not resolved.is_relative_to(companies):
        return None
    return resolved.relative_to(companies).parts[0].casefold()
