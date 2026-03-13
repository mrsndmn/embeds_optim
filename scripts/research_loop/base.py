"""Shared types and base classes for the research loop pipeline."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from .agent import AgentHelper
    from .config import ResearchLoopConfig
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


def stage_result_to_dict(r: StageResult, truncate_output: int = 4096) -> Dict[str, Any]:
    """Serialize StageResult to a JSON-safe dict. Truncates long output to keep state file small."""
    out = r.output
    if len(out) > truncate_output:
        out = out[:truncate_output] + "\n... (truncated)"
    return {
        "status": r.status.value,
        "message": r.message,
        "launched_jobs": r.launched_jobs,
        "failed_jobs": r.failed_jobs,
        "succeeded_jobs": r.succeeded_jobs,
        "output": out,
        "final_output": (r.final_output[:truncate_output] + "...") if len(r.final_output) > truncate_output else r.final_output,
        "extra": r.extra,
    }


def stage_result_from_dict(d: Dict[str, Any]) -> StageResult:
    """Deserialize StageResult from a dict (e.g. loaded from state file)."""
    status_val = d.get("status", "pending")
    try:
        status = StageStatus(status_val)
    except ValueError:
        status = StageStatus.PENDING
    return StageResult(
        status=status,
        message=d.get("message", ""),
        launched_jobs=d.get("launched_jobs", []),
        failed_jobs=d.get("failed_jobs", []),
        succeeded_jobs=d.get("succeeded_jobs", []),
        output=d.get("output", ""),
        final_output=d.get("final_output", ""),
        extra=d.get("extra", {}),
    )


def parse_stage_verdict(
    response: str,
    fail_keywords: Sequence[str] = ("failed", "error", "traceback", "syntax error"),
    pass_keywords: Sequence[str] = ("fixed", "all passed", "tests pass", "imports ok"),
    *,
    log_action: Any = None,
) -> Tuple[str, List[str]]:
    """Parse a structured JSON verdict from an agent response, with keyword fallback.

    Looks for a JSON block containing ``{"verdict": "pass"|"fail", "issues": [...]}``.
    If not found, falls back to keyword heuristics using *fail_keywords* (indicators of
    failure) and *pass_keywords* (indicators of resolution / success).

    Args:
        response: Full text response from the agent.
        fail_keywords: Keywords whose presence (in lowercase) suggests failure.
        pass_keywords: Keywords whose presence (in lowercase) suggests resolution.
        log_action: Optional callable ``(msg: str) -> None`` for logging progress.

    Returns:
        (verdict, issues) where verdict is ``"pass"`` or ``"fail"`` and issues is a
        (possibly empty) list of issue descriptions extracted from JSON.
    """
    _log = log_action or (lambda _msg: None)

    verdict: str | None = None
    issues: List[str] = []

    # Look for JSON block in response
    json_match = re.search(
        r'```json\s*(\{.*?\})\s*```',
        response,
        re.DOTALL | re.IGNORECASE,
    )
    if not json_match:
        # Try without code fence
        json_match = re.search(
            r'\{[\s\n]*"verdict"[\s\n]*:[\s\S]*?\}',
            response,
            re.IGNORECASE,
        )

    if json_match:
        try:
            json_str = json_match.group(1) if json_match.lastindex else json_match.group(0)
            data = json.loads(json_str)
            verdict = data.get("verdict", "").lower()
            issues = data.get("issues", [])
            if not isinstance(issues, list):
                issues = []
            _log(f"Parsed structured verdict: {verdict}, issues: {issues}")
        except (json.JSONDecodeError, AttributeError) as e:
            _log(f"Failed to parse JSON verdict: {e}")
            verdict = None

    # Fallback to keyword heuristics if no structured verdict found
    if verdict is None:
        _log("No structured verdict found, falling back to keyword heuristics")
        lower = response.lower()
        has_failure = any(kw in lower for kw in fail_keywords)
        has_resolution = any(kw in lower for kw in pass_keywords)
        verdict = "fail" if (has_failure and not has_resolution) else "pass"

    return (verdict, issues)


# ---------------------------------------------------------------------------
# Pipeline update interrupt (mid-pipeline /experiment_changes)
# ---------------------------------------------------------------------------

class PipelineUpdateInterrupt(Exception):
    """Raised when a new /experiment_changes arrives during a blocking operation."""

    def __init__(self, update: dict) -> None:
        self.update = update
        super().__init__(f"Pipeline update: {update.get('type', 'unknown')}")


# ---------------------------------------------------------------------------
# PipelineState (persistent, resumable)
# ---------------------------------------------------------------------------

@dataclass
class PipelineState:
    """Persistent state for the research loop. Saved to disk for resume after restart."""

    experiment_slug: str
    experiment_changes: str
    experiment_goal: str
    stages: List[str]
    current_stage: Optional[str] = None
    current_attempt: int = 1
    completed_stages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    pending_jobs: List[str] = field(default_factory=list)
    s3_backups: List[Dict[str, Any]] = field(default_factory=list)
    started_at: str = ""
    updated_at: str = ""
    claude_model: str = "sonnet"

    STATE_FILENAME = "artifacts/research_loop_state.json"
    RUN_HISTORY_FILENAME = "artifacts/research_loop_run_history.json"

    def _path(self, workdir: str) -> Path:
        return Path(workdir) / self.STATE_FILENAME

    def _tmp_path(self, workdir: str) -> Path:
        return Path(workdir) / (self.STATE_FILENAME + ".tmp")

    def save(self, workdir: str) -> None:
        """Write state atomically: save to a .tmp file, flush to disk, then move to target.

        This avoids corrupted state if the process is aborted (e.g. killed) while writing:
        the target file is only replaced after the full content is written and synced.
        """
        self.updated_at = datetime.now(tz=timezone.utc).isoformat()
        if not self.started_at:
            self.started_at = self.updated_at
        path = self._path(workdir)
        tmp = self._tmp_path(workdir)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment_slug": self.experiment_slug,
            "experiment_changes": self.experiment_changes,
            "experiment_goal": self.experiment_goal,
            "stages": self.stages,
            "current_stage": self.current_stage,
            "current_attempt": self.current_attempt,
            "completed_stages": self.completed_stages,
            "pending_jobs": self.pending_jobs,
            "s3_backups": self.s3_backups,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "claude_model": self.claude_model,
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, workdir: str) -> Optional[PipelineState]:
        """Load state from disk. Returns None if file missing or invalid."""
        path = Path(workdir) / cls.STATE_FILENAME
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load pipeline state from %s: %s", path, e)
            return None
        return cls(
            experiment_slug=data.get("experiment_slug", ""),
            experiment_changes=data.get("experiment_changes", ""),
            experiment_goal=data.get("experiment_goal", ""),
            stages=data.get("stages", []),
            current_stage=data.get("current_stage"),
            current_attempt=data.get("current_attempt", 1),
            completed_stages=data.get("completed_stages", {}),
            pending_jobs=data.get("pending_jobs", []),
            s3_backups=data.get("s3_backups", []),
            started_at=data.get("started_at", ""),
            updated_at=data.get("updated_at", ""),
            claude_model=data.get("claude_model", "sonnet"),
        )

    def archive_run_summary(self, workdir: str) -> None:
        """Append a summary of this completed run to the run history file.

        This preserves historical run data so the reflection stage can analyze
        past runs even when the state has been cleared.
        """
        history_path = Path(workdir) / self.RUN_HISTORY_FILENAME
        history_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing history
        history = []
        if history_path.exists():
            try:
                with open(history_path, encoding="utf-8") as f:
                    history = json.load(f)
                if not isinstance(history, list):
                    logger.warning("Run history file is not a list; resetting history")
                    history = []
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Failed to load run history from %s: %s", history_path, e)
                history = []

        # Build summary for this run
        run_summary = {
            "experiment_slug": self.experiment_slug,
            "experiment_changes": self.experiment_changes,
            "experiment_goal": self.experiment_goal,
            "stages": self.stages,
            "completed_stages": self.completed_stages,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "claude_model": self.claude_model,
        }

        # Append and save
        history.append(run_summary)

        # Keep only last 10 runs to prevent unbounded growth
        if len(history) > 10:
            history = history[-10:]

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        logger.info("Archived run summary to %s (history size: %d runs)", history_path, len(history))

    @classmethod
    def clear(cls, workdir: str) -> None:
        """Remove state file (and any .tmp)."""
        path = Path(workdir) / cls.STATE_FILENAME
        tmp = Path(workdir) / (cls.STATE_FILENAME + ".tmp")
        if path.exists():
            path.unlink()
        if tmp.exists():
            tmp.unlink()

    @classmethod
    def load_run_history(cls, workdir: str) -> List[Dict[str, Any]]:
        """Load the run history from the persistent history file.

        Returns a list of run summaries (most recent last).
        """
        history_path = Path(workdir) / cls.RUN_HISTORY_FILENAME
        if not history_path.exists():
            return []
        try:
            with open(history_path, encoding="utf-8") as f:
                history = json.load(f)
            if not isinstance(history, list):
                logger.warning("Run history file is not a list; returning empty history")
                return []
            return history
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load run history from %s: %s", history_path, e)
            return []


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
        config: Optional["ResearchLoopConfig"] = None,
        project_id: str = "",
    ):
        # Lazily import to avoid circular imports at module level
        if config is None:
            from .config import get_config
            config = get_config()

        self.config: ResearchLoopConfig = config  # type: ignore[assignment]
        self.workdir = workdir
        self.python_executable = python_executable
        self.profile = profile
        self.poll_interval = poll_interval
        self.job_timeout = job_timeout
        self.max_retries = max_retries
        self.experiment_goal = experiment_goal
        self.experiment_changes = experiment_changes
        self.project_id = project_id

        # Lazily assigned by the pipeline runner so circular imports are avoided.
        self.job_tracker: JobTracker = None  # type: ignore[assignment]
        self.agent: AgentHelper = None  # type: ignore[assignment]

        # Persistent state for resume (set by runner when stateful run)
        self.state: Optional["PipelineState"] = None

        # Accumulated history (available for agent context)
        self.stage_results: Dict[str, StageResult] = {}
        self.action_log: List[str] = []

        # Current experiment slug being worked on (set by planning stage)
        self.current_experiment_slug: Optional[str] = None

        # Optional: queue for mid-pipeline updates (bot -> experiment worker)
        self.update_queue: Optional[Any] = None  # multiprocessing.Queue
        self.telegram_token: str = ""
        self.telegram_chat_id: str = ""

    def check_for_update(self) -> Optional[Dict[str, Any]]:
        """Non-blocking check for pending updates. Returns update dict or None."""
        if self.update_queue is None:
            return None
        try:
            return self.update_queue.get_nowait()
        except queue.Empty:
            return None

    def check_for_update_or_raise(self) -> None:
        """If a pending update exists, raise PipelineUpdateInterrupt(update)."""
        update = self.check_for_update()
        if update is not None:
            raise PipelineUpdateInterrupt(update)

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
        self, cmd: List[str], ctx: PipelineContext, timeout: int = 600,
    ) -> subprocess.CompletedProcess:
        """Run a subprocess with PYTHONPATH=./src inside the project workdir.

        Args:
            cmd: Command and arguments to execute.
            ctx: Pipeline context for workdir and environment.
            timeout: Maximum execution time in seconds (default: 600s / 10 minutes).
                     Long enough for scripts to launch jobs and print output,
                     but short enough to detect hangs. Stages that need longer
                     can pass a custom timeout value.

        Returns:
            CompletedProcess with return code, stdout, stderr.
            If timeout occurs, returns a CompletedProcess with returncode=124
            (standard timeout exit code) and error message in stderr.
        """
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.join(ctx.workdir, "src")
        logger.info("Running: %s (timeout=%ds)", " ".join(cmd), timeout)
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, cwd=ctx.workdir, env=env, timeout=timeout,
            )
            if result.stdout:
                logger.debug("stdout:\n%s", result.stdout)
            if result.stderr:
                logger.debug("stderr:\n%s", result.stderr)
            return result
        except subprocess.TimeoutExpired as e:
            logger.error("Subprocess timed out after %d seconds: %s", timeout, " ".join(cmd))
            # Return a CompletedProcess-like object with timeout error
            # Use exit code 124 (standard timeout exit code used by GNU timeout command)
            timeout_msg = f"ERROR: Subprocess timed out after {timeout} seconds.\nCommand: {' '.join(cmd)}\n"
            if e.stdout:
                timeout_msg += f"\nPartial stdout:\n{e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout}"
            if e.stderr:
                timeout_msg += f"\nPartial stderr:\n{e.stderr.decode() if isinstance(e.stderr, bytes) else e.stderr}"
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=124,
                stdout=e.stdout.decode() if isinstance(e.stdout, bytes) and e.stdout else "",
                stderr=timeout_msg,
            )
