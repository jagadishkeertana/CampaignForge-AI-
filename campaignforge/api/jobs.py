"""One campaign as the API sees it: running in this process, or read back from app.db and its folder.

app.db holds the status, error, notes and times; the results are the run's own state.json, which
the studio writes after every step and `studio revise` updates. So a finished campaign looks the
same after the API restarts, and a revision made on the command line shows up.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from campaignforge.store import Campaign, company_of
from campaignforge.studio.graph import incomplete_stages
from campaignforge.studio.state import CampaignState

RUNNING_ELSEWHERE = "This campaign is not running in this API. Its results appear here when it finishes."


@dataclass
class Job:
    id: str
    request: str
    output_dir: Path
    created_at: datetime
    status: str = "running"           # running -> done | partial | failed | interrupted
    state: CampaignState | None = None
    error: str | None = None
    notes: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    finished_at: datetime | None = None
    company: str | None = None        # None: the default documents
    elsewhere: bool = False           # running, but not in this process (the command line)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, state: CampaignState) -> None:
        with self.lock:
            self.state = state


def saved_state(folder: Path) -> CampaignState:
    """state.json, with every file looked up by name inside `folder`: the run may have been made in a
    container or on another system, and no path written in the file can lead out of the folder."""
    state = CampaignState.model_validate_json((folder / "state.json").read_text("utf-8"))

    def here(path: Path | None, inside: Path = folder) -> Path | None:
        return None if path is None else inside / str(path).replace("\\", "/").rsplit("/", 1)[-1]

    return state.model_copy(update={
        "schedule_csv": here(state.schedule_csv), "copy_deck": here(state.copy_deck), "kit_zip": here(state.kit_zip),
        "banners": {p: here(path, folder / "banners") for p, path in state.banners.items()}})


def saved_job(row: Campaign, root: Path) -> Job:
    """The campaign of a row in app.db. `root`: the folder that holds app.db and companies/."""
    folder = Path(row.output_dir)
    job = Job(id=row.public_id, request=row.request, output_dir=folder, status=row.status, error=row.error,
              notes=list(row.notes), created_at=datetime.fromisoformat(row.created_at), company=row.company_id,
              finished_at=datetime.fromisoformat(row.finished_at) if row.finished_at else None)
    if row.status == "running":
        # Not opened: on Windows a reader makes the run's next os.replace of state.json fail.
        job.elsewhere = True
        job.notes.append(RUNNING_ELSEWHERE)
        return job
    if company_of(folder, root) != row.company_id:
        job.notes.append("The results are not shown: their folder does not belong to this campaign's company.")
        return job
    try:
        job.state = saved_state(folder)
    except FileNotFoundError:
        if row.status in ("done", "partial"):
            job.notes.append(f"The results are no longer in {folder}.")
    except (OSError, ValueError) as exc:      # ValueError: not JSON, or a state this version cannot read
        job.notes.append(f"The results in {folder} cannot be read ({type(exc).__name__}).")
    if job.state is not None and row.status == "partial":
        job.incomplete = incomplete_stages(job.state)
    return job
