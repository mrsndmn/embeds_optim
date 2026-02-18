"""Shared types and base classes for the research loop pipeline."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from .agent import AgentHelper
    from .job_tracker import JobTracker

logger = logging.getLogger("pipeline")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_FMT = "%(asctime)s [%(name)-10s] %(levelname)-7s %(message)s"
LOG_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(verbose: bool = True) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format=LOG_FMT, datefmt=LOG_DATE_FMT, stream=sys.stdout,
    )
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Enums & value objects
# ---------------------------------------------------------------------------

class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageResult:
    """Outcome of a single pipeline stage execution attempt."""
    status: StageStatus
    message: str = ""
    launched_jobs: List[Dict[str, Any]] = field(default_factory=list)
    failed_jobs: List[Dict[str, Any]] = field(default_factory=list)
    succeeded_jobs: List[str] = field(default_factory=list)
    output: str = ""
    """Full stage output (logs, subprocess stdout, etc.)."""
    final_output: str = ""
    """Agent message only (used e.g. for Telegram notifications)."""
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Experiment plan helpers
# ---------------------------------------------------------------------------

EXPERIMENTS_DIR = "experiments"


def list_experiment_plans(workdir: str) -> List[str]:
    """Return basenames (without .md) of experiment plan files."""
    exp_dir = Path(workdir) / EXPERIMENTS_DIR
    if not exp_dir.is_dir():
        return []
    return sorted(
        p.stem for p in exp_dir.glob("*.md")
        if p.stem != "example_exp"
    )


def read_experiment_plan(workdir: str, slug: str) -> str:
    """Read the markdown content of an experiment plan."""
    path = Path(workdir) / EXPERIMENTS_DIR / f"{slug}.md"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def write_experiment_plan(workdir: str, slug: str, content: str) -> Path:
    """Write (or overwrite) an experiment plan file. Returns the path."""
    exp_dir = Path(workdir) / EXPERIMENTS_DIR
    exp_dir.mkdir(parents=True, exist_ok=True)
    path = exp_dir / f"{slug}.md"
    path.write_text(content, encoding="utf-8")
    return path


def read_all_experiment_plans(workdir: str) -> str:
    """Concatenate all experiment plans into one string for agent context."""
    slugs = list_experiment_plans(workdir)
    if not slugs:
        return "(no experiment plans found)"
    parts: List[str] = []
    for slug in slugs:
        content = read_experiment_plan(workdir, slug)
        parts.append(f"--- experiments/{slug}.md ---\n{content}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# PipelineContext
# ---------------------------------------------------------------------------

class PipelineContext:
    """Shared mutable state threaded through all pipeline stages."""

    def __init__(
        self,
        workdir: str,
        python_executable: str,
        profile: str = "default",
        poll_interval: int = 30,
        job_timeout: int = 86400,
        max_retries: int = 3,
        experiment_goal: str = "",
        experiment_changes: str = "",
    ):
        self.workdir = workdir
        self.python_executable = python_executable
        self.profile = profile
        self.poll_interval = poll_interval
        self.job_timeout = job_timeout
        self.max_retries = max_retries
        self.experiment_goal = experiment_goal
        self.experiment_changes = experiment_changes

        # Lazily assigned by the pipeline runner so circular imports are avoided.
        self.job_tracker: JobTracker = None  # type: ignore[assignment]
        self.agent: AgentHelper = None  # type: ignore[assignment]

        # Accumulated history (available for agent context)
        self.stage_results: Dict[str, StageResult] = {}
        self.action_log: List[str] = []

        # Current experiment slug being worked on (set by planning stage)
        self.current_experiment_slug: Optional[str] = None

    def log_action(self, msg: str) -> None:
        self.action_log.append(msg)
        logger.info(msg)

    def recent_action_log(self, n: int = 30) -> str:
        """Return last *n* action-log entries as a string."""
        return "\n".join(self.action_log[-n:])


# ---------------------------------------------------------------------------
# PipelineStage ABC
# ---------------------------------------------------------------------------

class PipelineStage(ABC):
    """Base class for every stage in the research loop."""

    name: str = "unnamed"

    @abstractmethod
    async def execute(self, ctx: PipelineContext) -> StageResult:
        """Run the stage and return a result."""
        ...

    def _run_subprocess(
        self, cmd: List[str], ctx: PipelineContext,
    ) -> subprocess.CompletedProcess:
        """Run a subprocess with PYTHONPATH=./src inside the project workdir."""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.join(ctx.workdir, "src")
        logger.info("Running: %s", " ".join(cmd))
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=ctx.workdir, env=env,
        )
        if result.stdout:
            logger.debug("stdout:\n%s", result.stdout)
        if result.stderr:
            logger.debug("stderr:\n%s", result.stderr)
        return result
