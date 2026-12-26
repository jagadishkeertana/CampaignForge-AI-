"""What a studio run or revision of a company does differently, for the command line and the API.

This is the only list of it. Without a company every value is empty, so the defaults of
BrandGrounder and StudioDeps apply and nothing changes.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from campaignforge.company.workspace import Workspace
from campaignforge.studio.critic import COMPANY_CRITIC_SYSTEM

# The banner colour of a company whose documents and memory name none. Not DEFAULT_BRAND_COLOR,
# which is the sample brand's accent.
COMPANY_FALLBACK_COLOR = "#475569"


@dataclass(frozen=True)
class CompanySettings:
    grounder: dict[str, Any] = field(default_factory=dict)     # for BrandGrounder
    studio: dict[str, Any] = field(default_factory=dict)       # for StudioDeps
    no_logo: str = ""          # said once per run when the company has no logo


def company_settings(ws: Workspace | None) -> CompanySettings:
    if ws is None:
        return CompanySettings()
    return CompanySettings(
        grounder={"doc_types": ws.doc_types, "neutral_ctas": True},
        studio={"fallback_color": COMPANY_FALLBACK_COLOR, "critic_system": COMPANY_CRITIC_SYSTEM,
                "describe_product": True},
        no_logo="" if ws.paths.logo is not None else f"{ws.company.name} has no logo, so banners have no watermark")


def new_run_folder(ws: Workspace, now: datetime, run_id: str = "") -> Path:
    return ws.paths.runs / f"{now:%Y%m%d-%H%M%S}-{run_id or uuid.uuid4().hex[:6]}"
