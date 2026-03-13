"""Bot state persistence — load / save / ensure experiment slug and disabled stages."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Set

from .base import PipelineState

logger = logging.getLogger("pipeline")

BOT_STATE_FILENAME = "artifacts/research_loop_bot_state.json"


def load_bot_state(workdir: str) -> Optional[str]:
    """Load current_experiment_slug from bot state file. Returns None if missing or invalid."""
    data = load_bot_state_full(workdir)
    slug = data.get("current_experiment_slug")
    return str(slug).strip() if slug else None


def load_bot_state_full(workdir: str) -> dict:
    """Load full bot state: current_experiment_slug, disabled_stages, whitelisted_user_ids, pending_restart_requests. Missing keys use defaults."""
    path = Path(workdir) / BOT_STATE_FILENAME
    if not path.exists():
        return {
            "current_experiment_slug": None,
            "disabled_stages": [],
            "whitelisted_user_ids": [],
            "pending_restart_requests": [],
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        slug = data.get("current_experiment_slug")
        disabled = data.get("disabled_stages")
        whitelisted = data.get("whitelisted_user_ids")
        pending_restart = data.get("pending_restart_requests")
        return {
            "current_experiment_slug": str(slug).strip() if slug else None,
            "disabled_stages": list(disabled) if isinstance(disabled, list) else [],
            "whitelisted_user_ids": list(whitelisted) if isinstance(whitelisted, list) else [],
            "pending_restart_requests": list(pending_restart) if isinstance(pending_restart, list) else [],
        }
    except (OSError, json.JSONDecodeError, TypeError):
        return {
            "current_experiment_slug": None,
            "disabled_stages": [],
            "whitelisted_user_ids": [],
            "pending_restart_requests": [],
        }


def save_bot_state(
    workdir: str,
    current_experiment_slug: Optional[str] = None,
    disabled_stages: Optional[List[str]] = None,
    whitelisted_user_ids: Optional[List[str]] = None,
    pending_restart_requests: Optional[List[dict]] = None,
) -> None:
    """Persist bot state. None for a key means keep existing value."""
    path = Path(workdir) / BOT_STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_bot_state_full(workdir)
    if current_experiment_slug is not None:
        data["current_experiment_slug"] = current_experiment_slug
    if disabled_stages is not None:
        data["disabled_stages"] = list(disabled_stages)
    if whitelisted_user_ids is not None:
        data["whitelisted_user_ids"] = list(whitelisted_user_ids)
    if pending_restart_requests is not None:
        data["pending_restart_requests"] = list(pending_restart_requests)
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def load_whitelisted_user_ids(workdir: str) -> Set[str]:
    """Load whitelisted user IDs from bot state as a set."""
    data = load_bot_state_full(workdir)
    return set(data.get("whitelisted_user_ids") or [])


def add_whitelisted_user_id(workdir: str, user_id: str) -> None:
    """Add a user ID to the whitelist."""
    whitelisted = list(load_whitelisted_user_ids(workdir))
    if user_id not in whitelisted:
        whitelisted.append(user_id)
    save_bot_state(workdir, whitelisted_user_ids=whitelisted)


def remove_whitelisted_user_id(workdir: str, user_id: str) -> None:
    """Remove a user ID from the whitelist."""
    whitelisted = list(load_whitelisted_user_ids(workdir))
    if user_id in whitelisted:
        whitelisted.remove(user_id)
    save_bot_state(workdir, whitelisted_user_ids=whitelisted)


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
