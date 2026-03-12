"""Bot state persistence — load / save / ensure experiment slug and disabled stages."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

from .base import PipelineState

logger = logging.getLogger("pipeline")

BOT_STATE_FILENAME = "artifacts/research_loop_bot_state.json"


def load_bot_state(workdir: str) -> Optional[str]:
    """Load current_experiment_slug from bot state file. Returns None if missing or invalid."""
    data = load_bot_state_full(workdir)
    slug = data.get("current_experiment_slug")
    return str(slug).strip() if slug else None


def load_bot_state_full(workdir: str) -> dict:
    """Load full bot state: current_experiment_slug, disabled_stages. Missing keys use defaults."""
    path = Path(workdir) / BOT_STATE_FILENAME
    if not path.exists():
        return {"current_experiment_slug": None, "disabled_stages": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        slug = data.get("current_experiment_slug")
        disabled = data.get("disabled_stages")
        return {
            "current_experiment_slug": str(slug).strip() if slug else None,
            "disabled_stages": list(disabled) if isinstance(disabled, list) else [],
        }
    except (OSError, json.JSONDecodeError, TypeError):
        return {"current_experiment_slug": None, "disabled_stages": []}


def save_bot_state(
    workdir: str,
    current_experiment_slug: Optional[str] = None,
    disabled_stages: Optional[List[str]] = None,
) -> None:
    """Persist bot state. None for a key means keep existing value."""
    path = Path(workdir) / BOT_STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_bot_state_full(workdir)
    if current_experiment_slug is not None:
        data["current_experiment_slug"] = current_experiment_slug
    if disabled_stages is not None:
        data["disabled_stages"] = list(disabled_stages)
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def ensure_state_for_slug(workdir: str, experiment_slug: str) -> PipelineState:
    """Return existing state if slug matches, otherwise create a minimal state for the slug."""
    state = PipelineState.load(workdir)
    if state is not None and state.experiment_slug == experiment_slug:
        return state
    state = PipelineState(
        experiment_slug=experiment_slug,
        experiment_changes="",
        experiment_goal="",
        stages=[],
    )
    state.save(workdir)
    return state


def state_indicates_in_progress(state: PipelineState) -> bool:
    """True if state file suggests the pipeline was interrupted (e.g. bot restart)."""
    if state.current_stage is not None:
        return True
    if state.pending_jobs:
        return True
    # Completed all stages means pipeline finished; state would be cleared on next run
    if state.stages and set(state.completed_stages) < set(state.stages):
        return True
    return False
