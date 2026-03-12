#!/usr/bin/env python3
"""Entry-point for the research loop pipeline.

Can be invoked as:
    PYTHONPATH=./src python -m scripts.research_loop [OPTIONS]
    PYTHONPATH=./src python scripts/research_loop.py   [OPTIONS]   (shim)

Debug a specific job (download logs + run agent, no pipeline):
    PYTHONPATH=./src python -m scripts.research_loop --debug-job <job_id>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import dotenv
from mls.manager.job.utils import FINAL_JOB_STATUSES

from .agent import AgentHelper, _langfuse
from .command_log import CommandLog, CommandTimer
from .base import (
    PipelineContext,
    PipelineState,
    PipelineStage,
    StageStatus,
    list_experiment_plans,
    setup_logging,
)
from .job_tracker import JobTracker
from .pipeline import ResearchPipeline
from .telegram_notify import (
    get_telegram_admin_user_ids,
    get_updates,
    HELP_MESSAGE,
    parse_disable_stage_command,
    parse_enable_stage_command,
    parse_experiment_changes_command,
    parse_experiment_command,
    parse_experiment_list_command,
    parse_gpus_command,
    parse_help_command,
    parse_jobs_list_command,
    parse_kill_command,
    parse_kill_q_command,
    parse_kill_self_command,
    parse_kill_s3_bakup_command,
    parse_list_stages_command,
    parse_model_command,
    parse_q_command,
    parse_restart_command,
    parse_s3_backup_command,
    parse_s3_backup_list_command,
    parse_self_command,
    parse_status_command,
    send_telegram_reply,
    send_telegram_reply_html,
    send_telegram_reply_markdown,
    set_message_reaction,
    _escape_html,
)
from .stages import (
    AnalysisStage,
    CodingStage,
    EvaluationStage,
    ExperimentPlanningStage,
    HypothesisStage,
    ReflectionStage,
    ResultsStage,
    ReviewStage,
    TestingStage,
    TrainingStage,
)

logger = logging.getLogger("pipeline")

# Exit code when /restart is requested; run under a supervisor that restarts on this code
RESTART_EXIT_CODE = 77

BOT_STATE_FILENAME = "artifacts/research_loop_bot_state.json"


def _load_bot_state(workdir: str) -> Optional[str]:
    """Load current_experiment_slug from bot state file. Returns None if missing or invalid."""
    data = _load_bot_state_full(workdir)
    slug = data.get("current_experiment_slug")
    return str(slug).strip() if slug else None


def _load_bot_state_full(workdir: str) -> dict:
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


def _save_bot_state(
    workdir: str,
    current_experiment_slug: Optional[str] = None,
    disabled_stages: Optional[List[str]] = None,
) -> None:
    """Persist bot state. None for a key means keep existing value."""
    path = Path(workdir) / BOT_STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _load_bot_state_full(workdir)
    if current_experiment_slug is not None:
        data["current_experiment_slug"] = current_experiment_slug
    if disabled_stages is not None:
        data["disabled_stages"] = list(disabled_stages)
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Full pipeline = all stages in order
# ---------------------------------------------------------------------------

ALL_STAGES = [
    "hypothesis",
    "planning",
    "coding",
    "testing",
    "review",
    "training",
    "evaluation",
    "results",
    "analysis",
    "reflection",
]

DEFAULT_STAGES = [
    "planning",
    "coding",
    "testing",
    "review",
    "training",
    "evaluation",
    "results",
    "analysis",
    "reflection",
]


STAGE_MAP = {
    "hypothesis": HypothesisStage,
    "planning": ExperimentPlanningStage,
    "coding": CodingStage,
    "testing": TestingStage,
    "review": ReviewStage,
    "training": TrainingStage,
    "evaluation": EvaluationStage,
    "results": ResultsStage,
    "analysis": AnalysisStage,
    "reflection": ReflectionStage,
}


def _run_experiment_worker_async(
    workdir: str,
    python_executable: str,
    experiment_slug: str,
    experiment_changes: str,
    experiment_goal: str,
    profile: str,
    poll_interval: int,
    job_timeout: int,
    max_retries: int,
    update_queue: Any,
    telegram_token: str,
    telegram_chat_id: str,
    resume_from_state: bool = False,
    claude_model: str = "sonnet",
) -> None:
    """Async entry point for the experiment worker (run inside new process).

    If resume_from_state is True, or if state file exists and experiment_slug
    matches, load state and continue. Otherwise start fresh.
    Always runs determine_pipeline_restart to decide start stage and
    optional pending_jobs (returned by the agent from free-form text).
    """
    setup_logging(verbose=True)
    bot_state = _load_bot_state_full(workdir)
    disabled = list(bot_state.get("disabled_stages") or [])

    state = PipelineState.load(workdir)
    if resume_from_state or (state is not None and state.experiment_slug == experiment_slug):
        # Respect existing state: resume pipeline (e.g. after bot restart)
        if state is None:
            state = PipelineState(
                experiment_slug=experiment_slug,
                experiment_changes=experiment_changes,
                experiment_goal=experiment_goal or "",
                stages=[s.name for s in resolve_stages(DEFAULT_STAGES, skip=disabled, start_from=None)],
                claude_model=claude_model,
            )
        else:
            if experiment_changes:
                state.experiment_changes = experiment_changes
            if experiment_goal:
                state.experiment_goal = experiment_goal
            state.save(workdir)
        logger.info(
            "Resuming from state: experiment=%s current_stage=%s completed=%s pending_jobs=%s",
            state.experiment_slug,
            state.current_stage,
            list(state.completed_stages.keys()),
            state.pending_jobs,
        )
    else:
        # Fresh run: clear and create new state
        PipelineState.clear(workdir)
        stages_resolved = resolve_stages(DEFAULT_STAGES, skip=disabled, start_from=None)
        state = PipelineState(
            experiment_slug=experiment_slug,
            experiment_changes=experiment_changes,
            experiment_goal=experiment_goal or "",
            stages=[s.name for s in stages_resolved],
            claude_model=claude_model,
        )
        state.save(workdir)

    ctx = PipelineContext(
        workdir=workdir,
        python_executable=python_executable,
        profile=profile,
        poll_interval=poll_interval,
        job_timeout=job_timeout,
        max_retries=max_retries,
        experiment_goal=state.experiment_goal,
        experiment_changes=state.experiment_changes,
    )
    ctx.job_tracker = JobTracker(profile=profile)
    ctx.agent = AgentHelper(
        workdir=workdir,
        python_executable=python_executable,
        experiment_changes=ctx.experiment_changes,
        model=state.claude_model,
    )
    ctx.state = state
    ctx.current_experiment_slug = state.experiment_slug
    ctx.update_queue = update_queue
    ctx.telegram_token = telegram_token
    ctx.telegram_chat_id = telegram_chat_id

    async def _run_with_restart() -> None:
        # Apply determine_pipeline_restart for all experiment changes
        state_summary_parts = [
            f"Current experiment_changes: {state.experiment_changes!r}",
            f"Completed stages: {', '.join(state.completed_stages)}",
        ]
        if state.current_stage:
            state_summary_parts.append(f"Current stage: {state.current_stage}")
        if state.pending_jobs:
            state_summary_parts.append(f"Pending jobs: {', '.join(state.pending_jobs)}")
        state_summary = "\n".join(state_summary_parts)
        restart_from, new_desc, pending_jobs, pending_jobs_stage = await ctx.agent.determine_pipeline_restart(
            state_summary,
            state.experiment_changes or "",
            list(state.completed_stages.keys()),
        )
        if telegram_token and telegram_chat_id:
            msg = (
                f"Pipeline restart (startup)\n"
                f"Restart from stage: {restart_from}\n"
                f"Experiment changes: {new_desc or '—'}"
            )
            if pending_jobs:
                msg += f"\nPending jobs ({pending_jobs_stage}): {', '.join(pending_jobs)}"
            send_telegram_reply(telegram_token, telegram_chat_id, msg)
        # Apply restart: update description and clear completed stages from restart_from
        state.experiment_changes = new_desc or state.experiment_changes
        ctx.experiment_changes = state.experiment_changes
        ctx.agent.experiment_changes = state.experiment_changes
        try:
            idx = DEFAULT_STAGES.index(restart_from)
        except ValueError:
            idx = 0
        disabled_set = set(disabled)
        for name in DEFAULT_STAGES[idx:]:
            state.completed_stages.pop(name, None)
        state.current_stage = restart_from
        if pending_jobs and pending_jobs_stage in ("training", "evaluation"):
            state.pending_jobs = list(pending_jobs)
        else:
            state.pending_jobs = []
        state.save(workdir)
        logger.info(
            "Startup restart: from %s, description (len=%d)",
            restart_from, len(state.experiment_changes),
        )
        stages_to_run = [n for n in DEFAULT_STAGES[idx:] if n not in disabled_set]
        state.stages = stages_to_run
        state.save(workdir)
        stages = [STAGE_MAP[n]() for n in stages_to_run]
        pipeline = ResearchPipeline(stages=stages)
        await pipeline.run(ctx)

    try:
        asyncio.run(_run_with_restart())
    finally:
        if ctx.agent is not None:
            asyncio.run(ctx.agent.close_session())


def run_experiment_worker(
    workdir: str,
    python_executable: str,
    experiment_slug: str,
    experiment_changes: str,
    experiment_goal: str,
    profile: str,
    poll_interval: int,
    job_timeout: int,
    max_retries: int,
    update_queue: Any,
    telegram_token: str,
    telegram_chat_id: str,
    resume_from_state: bool = False,
    claude_model: str = "sonnet",
) -> None:
    """Process entry point: run the pipeline in a child process (picklable)."""
    try:
        _run_experiment_worker_async(
            workdir=workdir,
            python_executable=python_executable,
            experiment_slug=experiment_slug,
            experiment_changes=experiment_changes,
            experiment_goal=experiment_goal,
            profile=profile,
            poll_interval=poll_interval,
            job_timeout=job_timeout,
            max_retries=max_retries,
            update_queue=update_queue,
            telegram_token=telegram_token or "",
            telegram_chat_id=telegram_chat_id or "",
            resume_from_state=resume_from_state,
            claude_model=claude_model,
        )
    except Exception as e:
        logger = logging.getLogger("pipeline")
        logger.exception("Experiment worker failed: %s", e)
        raise


def run_q_worker(
    workdir: str,
    python_executable: str,
    question: str,
    message_id: int,
    telegram_token: str,
    telegram_chat_id: str,
    claude_model: str = "sonnet",
    user_id: int = 0,
) -> None:
    """Process entry point: answer /q and send reply (picklable)."""
    setup_logging(verbose=True)
    cmd_log = CommandLog(workdir)
    ctx = PipelineContext(
        workdir=workdir,
        python_executable=python_executable,
        experiment_changes="",
    )
    ctx.agent = AgentHelper(
        workdir=workdir,
        python_executable=python_executable,
        experiment_changes="",
        model=claude_model,
    )
    with CommandTimer() as timer:
        try:
            response = asyncio.run(
                ctx.agent.answer_question(
                    question,
                    langfuse_context={"operation": "telegram_q"},
                ),
            )
            send_telegram_reply_markdown(
                telegram_token,
                telegram_chat_id,
                response or "(no response)",
                reply_to_message_id=message_id,
            )
            stats = ctx.agent.last_stats
            cmd_log.log_agent_command(
                command="/q",
                raw_text=f"/q {question}",
                message_id=message_id,
                user_id=user_id,
                model=claude_model,
                started_at=timer.started_at,
                duration_sec=timer.duration_sec,
                tokens_input=stats.tokens_input,
                tokens_output=stats.tokens_output,
                cost_usd=stats.cost_usd,
                status="ok",
            )
        except Exception as exc:
            logging.getLogger("pipeline").exception("Q worker failed: %s", exc)
            send_telegram_reply(
                telegram_token,
                telegram_chat_id,
                f"Error: {exc!s}",
                reply_to_message_id=message_id,
            )
            cmd_log.log_agent_command(
                command="/q",
                raw_text=f"/q {question}",
                message_id=message_id,
                user_id=user_id,
                model=claude_model,
                started_at=timer.started_at,
                duration_sec=timer.duration_sec,
                status="error",
                error=str(exc),
            )
        finally:
            asyncio.run(ctx.agent.close_session())


def run_self_worker(
    workdir: str,
    python_executable: str,
    query: str,
    message_id: int,
    telegram_token: str,
    telegram_chat_id: str,
    claude_model: str = "sonnet",
    user_id: int = 0,
) -> None:
    """Process entry point: handle /self command for self-modification of research_loop code (picklable)."""
    setup_logging(verbose=True)
    cmd_log = CommandLog(workdir)
    ctx = PipelineContext(
        workdir=workdir,
        python_executable=python_executable,
        experiment_changes="",
    )
    ctx.agent = AgentHelper(
        workdir=workdir,
        python_executable=python_executable,
        experiment_changes="",
        model=claude_model,
    )
    with CommandTimer() as timer:
        try:
            response = asyncio.run(
                ctx.agent.self_modify_code(
                    query,
                    langfuse_context={"operation": "telegram_self"},
                ),
            )
            send_telegram_reply_markdown(
                telegram_token,
                telegram_chat_id,
                response or "(no response)",
                reply_to_message_id=message_id,
            )
            stats = ctx.agent.last_stats
            cmd_log.log_agent_command(
                command="/self",
                raw_text=f"/self {query}",
                message_id=message_id,
                user_id=user_id,
                model=claude_model,
                started_at=timer.started_at,
                duration_sec=timer.duration_sec,
                tokens_input=stats.tokens_input,
                tokens_output=stats.tokens_output,
                cost_usd=stats.cost_usd,
                status="ok",
            )
        except Exception as exc:
            logging.getLogger("pipeline").exception("Self worker failed: %s", exc)
            send_telegram_reply(
                telegram_token,
                telegram_chat_id,
                f"Error: {exc!s}",
                reply_to_message_id=message_id,
            )
            cmd_log.log_agent_command(
                command="/self",
                raw_text=f"/self {query}",
                message_id=message_id,
                user_id=user_id,
                model=claude_model,
                started_at=timer.started_at,
                duration_sec=timer.duration_sec,
                status="error",
                error=str(exc),
            )
        finally:
            asyncio.run(ctx.agent.close_session())


def _state_indicates_in_progress(state: PipelineState) -> bool:
    """True if state file suggests the pipeline was interrupted (e.g. bot restart)."""
    if state.current_stage is not None:
        return True
    if state.pending_jobs:
        return True
    # Completed all stages means pipeline finished; state would be cleared on next run
    if state.stages and set(state.completed_stages) < set(state.stages):
        return True
    return False


def _is_pid_alive(pid: int) -> bool:
    """Check whether process with pid exists."""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _s3cmd_path(python_executable: str) -> str:
    """Full path to s3cmd in the project Python environment."""
    return str(Path(python_executable).parent / "s3cmd")


def _backup_command(
    workdir: str,
    experiment_slug: str,
    python_executable: str,
    dt: Optional[datetime] = None,
) -> tuple[str, str]:
    now = dt or datetime.now(timezone.utc)
    date_time = now.strftime("%Y%m%d_%H%M%S")
    archive_name = f"artifacts_{date_time}.tar"
    s3_uri = f"s3://gigaeye-kandinsky-spark/AIRI-FusionBrain/{experiment_slug}/{archive_name}"
    artifacts_path = os.path.join(workdir, "artifacts")
    s3cmd = _s3cmd_path(python_executable)
    cmd = (
        f'tar -cvf - "{artifacts_path}" | '
        f"{s3cmd} --multipart-chunk-size-mb=500 --config /workspace-SR004.nfs2/s3cmd/.s3cfg "
        f'put - "{s3_uri}"'
    )
    return cmd, s3_uri


def _ensure_state_for_slug(workdir: str, experiment_slug: str) -> PipelineState:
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


def _collect_running_s3_backups(state: PipelineState) -> list[dict[str, Any]]:
    running: list[dict[str, Any]] = []
    for item in state.s3_backups:
        pid_raw = item.get("pid")
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            continue
        if _is_pid_alive(pid):
            running.append(item)
    return running


def _pop_finished_s3_backups(state: PipelineState) -> list[dict[str, Any]]:
    running: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    for item in state.s3_backups:
        pid_raw = item.get("pid")
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            finished.append(item)
            continue
        if _is_pid_alive(pid):
            running.append(item)
        else:
            finished.append(item)
    state.s3_backups = running
    return finished


def _start_s3_backup(
    workdir: str, experiment_slug: str, python_executable: str
) -> tuple[int, str, str]:
    cmd, s3_uri = _backup_command(workdir, experiment_slug, python_executable)
    log_dir = Path("/workspace-SR004.nfs2/arkhip/run/s3-backup")
    log_dir.mkdir(parents=True, exist_ok=True)
    project = Path(workdir).name
    pid = os.getpid()
    stdout_path = log_dir / f"{project}{pid}_stdout.log"
    stderr_path = log_dir / f"{project}{pid}_stderr.log"
    with open(stdout_path, "w") as fout, open(stderr_path, "w") as ferr:
        proc = subprocess.Popen(  # noqa: S603
            ["bash", "-lc", cmd],
            cwd=workdir,
            stdout=fout,
            stderr=ferr,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return proc.pid, cmd, s3_uri


def _list_s3_backups(
    experiment_slug: str, python_executable: str
) -> tuple[bool, str]:
    """List existing backups in S3 for the given experiment slug.

    Returns (success, message).
    """
    s3_prefix = f"s3://gigaeye-kandinsky-spark/AIRI-FusionBrain/{experiment_slug}/"
    s3cmd = _s3cmd_path(python_executable)
    cmd = [
        s3cmd,
        "--config", "/workspace-SR004.nfs2/s3cmd/.s3cfg",
        "ls", s3_prefix,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            return False, f"s3cmd failed (code={result.returncode}): {result.stderr or result.stdout}"
        lines = [ln.strip() for ln in result.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            return True, f"No backups found at {s3_prefix}"
        # s3cmd ls output format: "2024-01-15 12:00  size  s3://bucket/path/file"
        out_lines = [f"Backups at {s3_prefix}:"]
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 4:
                size = parts[2]
                uri = parts[3]
                name = uri.rsplit("/", 1)[-1] if "/" in uri else uri
                out_lines.append(f"  {name} ({size} bytes)")
            else:
                out_lines.append(f"  {ln}")
        return True, "\n".join(out_lines)
    except subprocess.TimeoutExpired:
        return False, "s3cmd ls timed out"
    except FileNotFoundError:
        return False, "s3cmd not found"
    except Exception as exc:
        return False, f"Error listing S3: {exc}"


def _kill_s3_backups(state: PipelineState) -> tuple[int, list[int]]:
    killed = 0
    alive: list[int] = []
    for item in state.s3_backups:
        pid_raw = item.get("pid")
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            continue
        if not _is_pid_alive(pid):
            continue
        try:
            os.killpg(pid, signal.SIGTERM)
            killed += 1
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
                killed += 1
            except OSError:
                alive.append(pid)
    return killed, alive


def _fetch_jobs_list(
    profile: str,
    limit: int = 10,
    filter_str: str = "",
) -> tuple[bool, str]:
    """Fetch list of recent MLS jobs and render as markdown table.

    Uses the mls ``get_list_jobs`` API to fetch all jobs (no status filter),
    then applies an optional substring filter on ``job_desc`` / ``job_name``.

    Returns (success, message_or_table).
    """
    try:
        from mls.manager.job.utils import (
            _api_call_with_retry,
            training_job_api_from_profile,
        )
    except ImportError:
        return False, "Error: mls library not available"

    try:
        _client, options = training_job_api_from_profile(profile)
        region = options["region"]

        def client_factory():
            return training_job_api_from_profile(profile)

        # Fetch more jobs to allow room for filtering; empty status tuple = all statuses
        fetch_limit = limit * 3 if filter_str else limit
        response = _api_call_with_retry(
            client_factory,
            "get_list_jobs",
            region,
            None,   # allocation_name
            (),     # status — empty tuple means all
            fetch_limit,
            0,      # offset
        )
        jobs = response.get("jobs", [])

        # Apply substring filter on job_desc and job_name
        if filter_str:
            filter_lower = filter_str.lower()
            jobs = [
                j for j in jobs
                if filter_lower in (j.get("job_desc") or "").lower()
                or filter_lower in (j.get("job_name") or "").lower()
            ]

        # Limit to requested number
        jobs = jobs[:limit]

        if not jobs:
            msg = "No jobs found"
            if filter_str:
                msg += f" matching filter '{filter_str}'"
            return True, msg

        # Build markdown table
        lines = ["| Status | Started | Duration | Description | GPUs |"]
        lines.append("|--------|---------|----------|-------------|-----:|")

        for job in jobs:
            status = job.get("status", "—")

            # Start time — prefer created_dt (ISO string from API)
            started = job.get("created_dt") or "—"
            if started != "—":
                try:
                    dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
                    started = dt.strftime("%m-%d %H:%M")
                except Exception:
                    if len(started) > 16:
                        started = started[:16]

            # Duration — API returns e.g. "6335s"; parse numeric seconds
            raw_dur = job.get("duration") or ""
            duration = "—"
            if raw_dur:
                try:
                    dur_sec = int(str(raw_dur).rstrip("s"))
                    h, rem = divmod(dur_sec, 3600)
                    m, s = divmod(rem, 60)
                    duration = f"{h}h{m:02d}m" if h > 0 else f"{m}m{s:02d}s"
                except (ValueError, TypeError):
                    duration = str(raw_dur)

            # Description (truncate to 80 chars)
            desc = job.get("job_desc") or ""
            if len(desc) > 80:
                desc = desc[:77] + "..."
            if not desc:
                desc = "—"
            # Escape pipe characters so they don't break the table
            desc = desc.replace("|", "\\|")

            # GPU count
            gpus = job.get("gpu_count", "—")
            if gpus is None:
                gpus = "—"

            lines.append(f"| {status} | {started} | {duration} | {desc} | {gpus} |")

        table = "\n".join(lines)
        return True, table

    except Exception as exc:
        logger.exception("Error fetching jobs list: %s", exc)
        return False, f"Error fetching jobs: {exc}"


def _fetch_gpu_instance_types(profile: str) -> tuple[bool, str]:
    """Fetch available GPU instance types from MLS and render as markdown table.

    Filters to show only a100.* instance types.

    Returns (success, message_or_table).
    """
    try:
        from mls.manager.job.utils import training_job_api_from_profile
    except ImportError:
        return False, "Error: mls library not available"

    try:
        api, options = training_job_api_from_profile(profile)
        region = options["region"]
        response = api.instance_types(region)
        instance_types = response.get("instance_types", [])

        if not instance_types:
            return True, "No instance types available"

        # Filter to only a100.* instances
        import fnmatch
        instance_types = [
            it for it in instance_types
            if fnmatch.fnmatch(it.get("key", ""), "a100.*")
        ]

        if not instance_types:
            return True, "No a100.* instance types available"

        # Build markdown table (no sorting)
        lines = ["| Available | Instance Type | Name |"]
        lines.append("|----------:|:--------------|:-----|")

        for it in instance_types:
            count = it.get("count", 0)
            key = it.get("key", "—")
            name = it.get("name", "—")
            # Escape pipe characters in name
            name = name.replace("|", "\\|")
            # Color-code availability: ✅ if count > 0, ❌ otherwise
            avail_icon = "✅" if count > 0 else "❌"
            lines.append(f"| {avail_icon} {count} | `{key}` | {name} |")

        table = "\n".join(lines)
        return True, table

    except Exception as exc:
        logger.exception("Error fetching GPU instance types: %s", exc)
        return False, f"Error fetching GPU instance types: {exc}"


def _format_status(
    workdir: str,
    experiment_proc: Optional[multiprocessing.Process],
    experiment_model: str,
    q_procs: List[tuple[int, multiprocessing.Process, str, int, str]],
    self_procs: List[tuple[int, multiprocessing.Process, str, int, str]],
    experiment_slug: str,
    profile: str,
) -> str:
    """Build /status message as HTML: active tasks, stage progress, q state, self state, git info.

    Args:
        experiment_model: Claude model used by the experiment worker process
        q_procs: List of (req_num, process, query_text, message_id, model)
        self_procs: List of (req_num, process, query_text, message_id, model)
    """
    lines: List[str] = []
    state_for_backup = PipelineState.load(workdir)

    def _row(label: str, value: str, code_value: bool = True) -> str:
        v = _escape_html(value)
        if code_value:
            v = f"<code>{v}</code>"
        return f"<b>{label}</b> {v}"

    if experiment_proc is not None and experiment_proc.is_alive():
        state = state_for_backup
        if state is not None:
            elapsed = ""
            if state.started_at:
                try:
                    start = datetime.fromisoformat(state.started_at.replace("Z", "+00:00"))
                    delta = datetime.now(timezone.utc) - start
                    total_sec = int(delta.total_seconds())
                    h, r = divmod(total_sec, 3600)
                    m, s = divmod(r, 60)
                    elapsed = f", {h}h {m}m {s}s"
                except Exception:
                    pass
            stage_name = state.current_stage or "—"
            lines.append(
                _row("Pipeline", "running", code_value=False)
                + f" · stage <code>{_escape_html(stage_name)}</code>"
                + f" · attempt {state.current_attempt}{elapsed}"
                + f" · model <code>{_escape_html(experiment_model)}</code>"
            )
            lines.append(_row("Experiment", state.experiment_slug))
            if state.experiment_changes:
                changes = state.experiment_changes.strip()
                if len(changes) > 300:
                    changes = changes[:297] + "..."
                lines.append(_row("Changes", changes, code_value=False))
            else:
                lines.append(_row("Changes", "—", code_value=False))
        else:
            lines.append(_row("Pipeline", "running", code_value=False))
            lines.append(_row("Experiment", experiment_slug))
    else:
        lines.append(_row("Pipeline", "idle", code_value=False))
        lines.append(_row("Experiment", experiment_slug))

    claude = state_for_backup.claude_model if state_for_backup else "sonnet (default)"
    lines.append(_row("Claude", claude) + " (default for new processes)")

    def _iter_string_values(data: Any) -> List[str]:
        out: List[str] = []
        if isinstance(data, str):
            out.append(data)
        elif isinstance(data, dict):
            for value in data.values():
                out.extend(_iter_string_values(value))
        elif isinstance(data, list):
            for value in data:
                out.extend(_iter_string_values(value))
        return out

    def _extract_master_host_prefix(status_payload: dict[str, Any]) -> Optional[str]:
        for raw in _iter_string_values(status_payload):
            dotted = re.search(r"\.(lm-mpi-job-[a-z0-9-]+)", raw)
            if dotted:
                return dotted.group(1)
            master = re.search(r"(lm-mpi-job-[a-z0-9-]+)-mpimaster-0", raw)
            if master:
                return master.group(1)
        return None

    def _eta_from_payload(payload: dict[str, Any]) -> str:
        eta_hms = payload.get("estimated_remaining_hms")
        if isinstance(eta_hms, str) and eta_hms.strip():
            return eta_hms
        eta_seconds = payload.get("estimated_remaining_seconds")
        if isinstance(eta_seconds, (int, float)):
            total = max(0, int(eta_seconds))
            hours, rem = divmod(total, 3600)
            minutes, seconds = divmod(rem, 60)
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return "unknown"

    def _read_run_jobs_metric(prefix: str) -> Optional[dict[str, Any]]:
        path = Path("/workspace-SR004.nfs2/arkhip/run-jobs") / f"{prefix}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _collect_training_job_names(state: PipelineState) -> List[str]:
        names: List[str] = []
        names.extend(state.pending_jobs)
        training_stage = state.completed_stages.get("training", {})
        names.extend(training_stage.get("succeeded_jobs", []))
        for item in training_stage.get("failed_jobs", []):
            if isinstance(item, dict) and item.get("job_name"):
                names.append(str(item["job_name"]))
        for item in training_stage.get("launched_jobs", []):
            if isinstance(item, dict) and item.get("job_name"):
                names.append(str(item["job_name"]))
        seen: set[str] = set()
        unique: List[str] = []
        for name in names:
            if not name or name in seen:
                continue
            seen.add(name)
            unique.append(name)
        return unique

    if state_for_backup is not None:
        training_job_names = _collect_training_job_names(state_for_backup)
        if training_job_names:
            lines.append("")
            lines.append(f"<b>Training jobs</b> ({len(training_job_names)} tracked)")
            tracker = JobTracker(profile=profile)
            for job_name in training_job_names:
                try:
                    info = tracker.get_status(job_name)
                    raw_status = str(info.get("status", "unknown"))
                except Exception as exc:
                    lines.append(f"  · <code>{_escape_html(job_name)}</code> unknown ({_escape_html(str(exc))})")
                    continue
                j = _escape_html(job_name)
                if raw_status in FINAL_JOB_STATUSES:
                    lines.append(f"  · <code>{j}</code> done ({_escape_html(raw_status)})")
                else:
                    prefix = _extract_master_host_prefix(info)
                    eta = "unknown"
                    if prefix:
                        payload = _read_run_jobs_metric(prefix)
                        if payload is not None:
                            eta = _eta_from_payload(payload)
                    lines.append(f"  · <code>{j}</code> {_escape_html(raw_status)} · eta {_escape_html(eta)}")

    lines.append("")
    alive_q = [e for e in q_procs if e[1].is_alive()]
    if alive_q:
        lines.append(_row("Q handler", f"running ({len(alive_q)})", code_value=False))
        for req_num, _proc, query_text, _mid, model in alive_q:
            truncated = query_text[:80] + ("…" if len(query_text) > 80 else "")
            lines.append(f"  · #{req_num} <code>{_escape_html(truncated)}</code> · model <code>{_escape_html(model)}</code>")
    else:
        lines.append(_row("Q handler", "idle", code_value=False))

    alive_self = [e for e in self_procs if e[1].is_alive()]
    if alive_self:
        lines.append(_row("Self handler", f"running ({len(alive_self)})", code_value=False))
        for req_num, _proc, query_text, _mid, model in alive_self:
            truncated = query_text[:80] + ("…" if len(query_text) > 80 else "")
            lines.append(f"  · #{req_num} <code>{_escape_html(truncated)}</code> · model <code>{_escape_html(model)}</code>")
    else:
        lines.append(_row("Self handler", "idle", code_value=False))

    if state_for_backup is not None:
        running_backups = _collect_running_s3_backups(state_for_backup)
        if running_backups:
            lines.append(_row("S3 backup", f"running ({len(running_backups)})", code_value=False))
            for item in running_backups:
                pid = item.get("pid", "—")
                uri = _escape_html(str(item.get("s3_uri", "—")))
                lines.append(f"  · pid <code>{pid}</code> {uri}")
        else:
            lines.append(_row("S3 backup", "idle", code_value=False))
    else:
        lines.append(_row("S3 backup", "idle", code_value=False))

    lines.append("")
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=workdir,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=workdir,
            text=True,
        ).strip()
        lines.append(f"<b>Git</b> <code>{_escape_html(rev)}</code> (branch: <code>{_escape_html(branch)}</code>)")
    except Exception:
        lines.append(_row("Git", "—", code_value=False))
    return "\n".join(lines)


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Research loop — agentic pipeline for hypothesis generation, "
            "experiment planning, coding, testing, review, training, "
            "evaluation, and analysis."
        ),
    )

    # MLS / job settings
    parser.add_argument(
        "--profile", default="default",
        help="MLS profile name (default: default).",
    )
    parser.add_argument(
        "--poll-interval", type=int, default=30,
        help="Seconds between job status polls (default: 30).",
    )
    parser.add_argument(
        "--job-timeout", type=int, default=86400*7,
        help="Max seconds to wait for a batch of jobs (default: 86400*7 = 7 days).",
    )
    parser.add_argument(
        "--max-retries",
        "--max_retries",
        type=int,
        default=5,
        help="Max retry attempts per stage on failure (default: 3).",
    )

    # Stage selection
    parser.add_argument(
        "--stages", nargs="+", default=None, metavar="STAGE",
        choices=ALL_STAGES,
        help=(
            "Run only these stages (in the given order). "
            f"Available: {', '.join(DEFAULT_STAGES)}. "
            "Default: all stages except hypothesis."
        ),
    )
    parser.add_argument(
        "--skip", nargs="+", default=[], metavar="STAGE",
        choices=ALL_STAGES,
        help="Skip these stages (subtracted from --stages or default list).",
    )
    parser.add_argument(
        "--start-from", default=None, metavar="STAGE",
        choices=ALL_STAGES,
        help="Start from this stage (skip all stages before it).",
    )

    # Experiment context (required for pipeline; omit for --debug-job)
    parser.add_argument(
        "--experiment_slug",
        "--experiment-slug",
        default=None,
        help=(
            "Experiment slug. Required only when no saved experiment exists in bot state "
            "(artifacts/research_loop_bot_state.json). After first run with this flag, "
            "or after /experiment, it can be omitted."
        ),
    )
    parser.add_argument(
        "--experiment-goal", default="",
        help="High-level goal for hypothesis generation (free text).",
    )
    parser.add_argument(
        "--experiment-changes",
        "--experiment_changes",
        dest="experiment_changes",
        default="",
        help=(
            "User-requested changes for the experiment. Passed to all subagents; "
            "takes precedence over conclusions and observations in experiment files."
        ),
    )

    # Debug: run agent on a specific job's logs (no pipeline)
    parser.add_argument(
        "--debug-job", metavar="JOB_ID", default=None,
        help=(
            "Download logs for this MLS job and run the agent to debug the failure. "
            "Exits after the debug session (no pipeline stages run)."
        ),
    )
    parser.add_argument(
        "--model", default="sonnet", choices=("opus", "sonnet"),
        help="Claude model for the code agent (default: sonnet). Used in --debug-job mode.",
    )

    # State / resume
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing pipeline state and start a fresh run (clears state file).",
    )

    # Misc
    parser.add_argument(
        "--verbose", action="store_true", default=True,
        help="Enable DEBUG-level logging (default: True).",
    )
    parser.add_argument(
        "--disable-langfuse",
        action="store_true",
        help="Disable Langfuse observability (no traces sent).",
    )

    return parser.parse_args()


def resolve_stages(
    stage_names: List[str],
    skip: Optional[List[str]] = None,
    start_from: Optional[str] = None,
) -> List[PipelineStage]:
    """Build the ordered list of stages. start_from skips all stages before it."""
    names = list(stage_names)
    if start_from:
        try:
            idx = names.index(start_from)
            names = names[idx:]
        except ValueError:
            pass
    skip_set = set(skip or [])
    names = [n for n in names if n not in skip_set]
    return [STAGE_MAP[n]() for n in names]


async def run_debug_job(args: argparse.Namespace) -> None:
    """Download job logs and run agent to debug failure (--debug-job)."""
    setup_logging(verbose=args.verbose)
    workdir = os.getcwd().replace(
        "/mnt/virtual_ai0001053-00054_SR004-nfs2/",
        "/workspace-SR004.nfs2/",
    )
    python_executable = sys.executable
    job_id = args.debug_job

    logger.info("Debug job mode: job_id=%s", job_id)
    ctx = PipelineContext(
        workdir=workdir,
        python_executable=python_executable,
        profile=args.profile,
        poll_interval=args.poll_interval,
        job_timeout=args.job_timeout,
        max_retries=args.max_retries,
        experiment_goal=args.experiment_goal,
        experiment_changes=args.experiment_changes,
    )
    ctx.job_tracker = JobTracker(profile=args.profile)
    ctx.agent = AgentHelper(
        workdir=workdir,
        python_executable=python_executable,
        experiment_changes=ctx.experiment_changes,
        model=args.model,
    )

    try:
        logger.info("Downloading logs for job %s...", job_id)
        logs = ctx.job_tracker.get_logs(job_id)
        logger.info("Downloaded %d bytes of logs", len(logs))
    except Exception as exc:
        logger.exception("Failed to download logs for job %s: %s", job_id, exc)
        sys.exit(1)

    context = (
        "Debug triggered from CLI: python -m scripts.research_loop --debug-job "  # noqa: E501
        f"{job_id}. No pipeline stage context available."
    )
    try:
        response, _ = await ctx.agent.debug_failure(
            stage_name="debug",
            job_name=job_id,
            logs=logs,
            context=context,
        )
        logger.info("Agent debug response:\n%s", response)
    finally:
        await ctx.agent.close_session()


async def async_main() -> None:
    args = build_args()

    if getattr(args, "disable_langfuse", False):
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

    if args.debug_job:
        await run_debug_job(args)
        return

    workdir = os.getcwd()
    workdir = workdir.replace(
        "/mnt/virtual_ai0001053-00054_SR004-nfs2/",
        "/workspace-SR004.nfs2/",
    )
    args.experiment_slug = (args.experiment_slug or "").strip() or _load_bot_state(workdir)
    if not args.experiment_slug:
        print(
            "error: No experiment set. Use --experiment_slug SLUG on first run, "
            "or ensure artifacts/research_loop_bot_state.json exists (e.g. after /experiment).",
            file=sys.stderr,
        )
        sys.exit(1)
    _save_bot_state(workdir, current_experiment_slug=args.experiment_slug)

    setup_logging(verbose=args.verbose)

    python_executable = sys.executable

    logger.info("Research loop starting")
    logger.info("  workdir:    %s", workdir)
    logger.info("  experiment: %s", args.experiment_slug)
    logger.info("  python:     %s", python_executable)
    logger.info("  profile:    %s", args.profile)
    logger.info("  poll:       %ds", args.poll_interval)
    logger.info("  timeout:    %ds", args.job_timeout)
    logger.info("  retries:    %d", args.max_retries)

    if args.experiment_changes or args.start_from is not None:
        logger.info("\n\nChanges:    %s", args.experiment_changes)

        state: Optional[PipelineState] = None
        if not getattr(args, "no_resume", False):
            state = PipelineState.load(workdir)
            if state is not None and state.experiment_slug != args.experiment_slug:
                state = None
            if state is not None:
                logger.info(
                    "Resuming previous run: experiment=%s current_stage=%s completed=%s",
                    state.experiment_slug,
                    state.current_stage,
                    list(state.completed_stages.keys()),
                )
                if state.pending_jobs:
                    logger.info("  pending_jobs: %s", state.pending_jobs)

        if state is None:
            if getattr(args, "no_resume", False):
                PipelineState.clear(workdir)
            resolved = resolve_stages(
                args.stages or DEFAULT_STAGES,
                skip=args.skip,
                start_from=args.start_from,
            )
            stage_names = [s.name for s in resolved]
            state = PipelineState(
                experiment_slug=args.experiment_slug,
                experiment_changes=args.experiment_changes or "",
                experiment_goal=args.experiment_goal or "",
                stages=stage_names,
            )
            state.save(workdir)

        ctx = PipelineContext(
            workdir=workdir,
            python_executable=python_executable,
            profile=args.profile,
            poll_interval=args.poll_interval,
            job_timeout=args.job_timeout,
            max_retries=args.max_retries,
            experiment_goal=state.experiment_goal,
            experiment_changes=state.experiment_changes,
        )
        ctx.job_tracker = JobTracker(profile=args.profile)
        ctx.agent = AgentHelper(
            workdir=workdir,
            python_executable=python_executable,
            experiment_changes=ctx.experiment_changes,
            model=state.claude_model,
        )
        ctx.state = state
        ctx.current_experiment_slug = state.experiment_slug

        stages = [STAGE_MAP[n]() for n in state.stages]
        logger.info("  stages:     %s", " -> ".join([s.name for s in stages]))

        pipeline = ResearchPipeline(stages=stages)
        results = await pipeline.run(ctx)
    else:
        logger.info("\n\nNo changes requested, polling for Telegram commands...")

        token = os.environ.get("TELEGRAM_BOT_TOKEN") or ""
        chat_id = os.environ.get("TELEGRAM_CHAT_ID") or ""
        admin_user_ids = get_telegram_admin_user_ids()
        if admin_user_ids:
            logger.info("Telegram command whitelist: %s", sorted(admin_user_ids))

        update_queue: Optional[multiprocessing.Queue] = None
        experiment_proc: Optional[multiprocessing.Process] = None
        experiment_model: str = "sonnet"  # Track model used by experiment worker
        # Parallel /q and /self support: list of (req_number, process, query_text, message_id, model)
        q_procs: List[tuple[int, multiprocessing.Process, str, int, str]] = []
        self_procs: List[tuple[int, multiprocessing.Process, str, int, str]] = []
        q_counter = 0  # monotonically increasing request number for /q
        self_counter = 0  # monotonically increasing request number for /self

        current_experiment_slug = _load_bot_state(workdir) or args.experiment_slug
        _save_bot_state(workdir, current_experiment_slug=current_experiment_slug)
        logger.info("Current experiment: %s", current_experiment_slug)

        # If state file indicates pipeline was in progress (e.g. bot restarted), resume it
        # only if there were experiment changes requested
        startup_state = PipelineState.load(workdir)
        if (
            startup_state is not None
            and _state_indicates_in_progress(startup_state)
            and startup_state.experiment_slug == current_experiment_slug
            and startup_state.experiment_changes.strip()  # Only resume if changes were requested
        ):
            logger.info(
                "Resuming in-progress pipeline on startup: experiment=%s current_stage=%s",
                startup_state.experiment_slug,
                startup_state.current_stage,
            )
            update_queue = multiprocessing.Queue()
            experiment_model = startup_state.claude_model
            experiment_proc = multiprocessing.Process(
                target=run_experiment_worker,
                args=(
                    workdir,
                    python_executable,
                    startup_state.experiment_slug,
                    startup_state.experiment_changes,
                    startup_state.experiment_goal,
                    args.profile,
                    args.poll_interval,
                    args.job_timeout,
                    args.max_retries,
                    update_queue,
                    token,
                    chat_id,
                    True,  # resume_from_state
                    experiment_model,
                ),
            )
            experiment_proc.start()
            # Send /status-like message on startup resume
            if token and chat_id:
                status_text = _format_status(
                    workdir, experiment_proc, experiment_model, q_procs, self_procs, current_experiment_slug, args.profile,
                )
                status_text = "🔄 <b>Bot restarted — resuming pipeline</b>\n\n" + status_text
                send_telegram_reply_html(token, chat_id, status_text)
        elif (
            startup_state is not None
            and _state_indicates_in_progress(startup_state)
            and startup_state.experiment_slug == current_experiment_slug
            and not startup_state.experiment_changes.strip()
        ):
            logger.info(
                "Clearing stale in-progress state on startup (no experiment changes): experiment=%s",
                startup_state.experiment_slug,
            )
            # Clear the state since there were no changes requested
            startup_state.current_stage = None
            startup_state.current_attempt = 1
            startup_state.pending_jobs = []
            startup_state.save(workdir)

        # Send /status-like message on startup when no pipeline was resumed
        if experiment_proc is None and token and chat_id:
            status_text = _format_status(
                workdir, experiment_proc, experiment_model, q_procs, self_procs, current_experiment_slug, args.profile,
            )
            status_text = "🔄 <b>Bot restarted</b>\n\n" + status_text
            send_telegram_reply_html(token, chat_id, status_text)

        # Prime offset so we only process messages sent after pipeline started
        offset, _ = get_updates(token, chat_id, 0, timeout_sec=0)
        cmd_log = CommandLog(workdir)
        poll_timeout = 30
        backup_check_interval_sec = 1 * 60
        next_backup_check_at = time.monotonic() + backup_check_interval_sec
        while True:
            if experiment_proc is not None and not experiment_proc.is_alive():
                experiment_proc.join()
                experiment_proc = None
            # Clean up finished /q processes
            alive_q: List[tuple[int, multiprocessing.Process, str, int, str]] = []
            for entry in q_procs:
                if entry[1].is_alive():
                    alive_q.append(entry)
                else:
                    entry[1].join()
            q_procs = alive_q
            # Clean up finished /self processes
            alive_self: List[tuple[int, multiprocessing.Process, str, int, str]] = []
            for entry in self_procs:
                if entry[1].is_alive():
                    alive_self.append(entry)
                else:
                    entry[1].join()
            self_procs = alive_self

            now = time.monotonic()
            if now >= next_backup_check_at:
                state = PipelineState.load(workdir)
                if state is not None and state.experiment_slug == current_experiment_slug and state.s3_backups:
                    finished = _pop_finished_s3_backups(state)
                    if finished:
                        state.save(workdir)
                        for item in finished:
                            send_telegram_reply(
                                token,
                                chat_id,
                                "S3 backup finished.\n"
                                f"pid={item.get('pid', '—')}\n"
                                f"target={item.get('s3_uri', '—')}",
                            )
                next_backup_check_at = time.monotonic() + backup_check_interval_sec

            offset, messages = get_updates(token, chat_id, offset, timeout_sec=poll_timeout)
            for text, message_id, user_id in messages:
                if admin_user_ids and str(user_id) not in admin_user_ids:
                    logger.debug("Ignoring message from non-admin user_id=%s", user_id)
                    continue

                if parse_help_command(text):
                    cmd_log.log_simple_command("/help", text, message_id, user_id)
                    send_telegram_reply(
                        token, chat_id, HELP_MESSAGE.strip(),
                        reply_to_message_id=message_id,
                    )
                    continue

                if parse_experiment_list_command(text):
                    cmd_log.log_simple_command("/experiment_list", text, message_id, user_id)
                    slugs = list_experiment_plans(workdir)
                    if not slugs:
                        msg = "No experiments found (no experiments/*.md files, or only example_exp)."
                    else:
                        lines = [f"Experiments ({len(slugs)}):"]
                        for s in slugs:
                            mark = " ← current" if s == current_experiment_slug else ""
                            lines.append(f"  • {s}{mark}")
                        msg = "\n".join(lines)
                    send_telegram_reply(
                        token,
                        chat_id,
                        msg,
                        reply_to_message_id=message_id,
                    )
                    continue

                experiment_slug_arg = parse_experiment_command(text)
                if experiment_slug_arg is not None:
                    cmd_log.log_simple_command("/experiment", text, message_id, user_id)
                    current_experiment_slug = experiment_slug_arg
                    _save_bot_state(workdir, current_experiment_slug=current_experiment_slug)
                    slugs = list_experiment_plans(workdir)
                    note = " (no experiments/*.md yet)" if current_experiment_slug not in slugs else ""
                    send_telegram_reply(
                        token,
                        chat_id,
                        f"Current experiment set to `{current_experiment_slug}`.{note}",
                        reply_to_message_id=message_id,
                    )
                    continue

                model_choice = parse_model_command(text)
                if model_choice is not None:
                    cmd_log.log_simple_command("/model", text, message_id, user_id)
                    state = _ensure_state_for_slug(workdir, current_experiment_slug)
                    state.claude_model = model_choice
                    state.save(workdir)
                    send_telegram_reply(
                        token,
                        chat_id,
                        f"Claude code agent model set to `{model_choice}`. "
                        "Next pipeline run and /q will use it.",
                        reply_to_message_id=message_id,
                    )
                    continue

                if parse_kill_command(text):
                    cmd_log.log_simple_command("/kill", text, message_id, user_id)
                    if experiment_proc is not None and experiment_proc.is_alive():
                        experiment_proc.terminate()
                        experiment_proc.join(timeout=10)
                        experiment_proc = None
                    state = PipelineState.load(workdir)
                    if state is not None:
                        backups = list(state.s3_backups)
                        state.current_stage = None
                        state.current_attempt = 1
                        state.completed_stages = {}
                        state.pending_jobs = []
                        state.experiment_changes = ""
                        state.s3_backups = backups
                        state.save(workdir)
                    else:
                        PipelineState.clear(workdir)
                    send_telegram_reply(
                        token, chat_id, "Experiment handler killed and pipeline state cleaned.",
                        reply_to_message_id=message_id,
                    )
                    continue

                kill_q_arg = parse_kill_q_command(text)
                if kill_q_arg is not None:
                    cmd_log.log_simple_command("/kill_q", text, message_id, user_id)
                    alive_q_procs = [e for e in q_procs if e[1].is_alive()]
                    if not alive_q_procs:
                        send_telegram_reply(
                            token, chat_id, "No /q handlers running.",
                            reply_to_message_id=message_id,
                        )
                    elif isinstance(kill_q_arg, int):
                        # Kill specific request by number
                        target = [e for e in alive_q_procs if e[0] == kill_q_arg]
                        if target:
                            target[0][1].terminate()
                            target[0][1].join(timeout=10)
                            q_procs = [e for e in q_procs if e[0] != kill_q_arg]
                            send_telegram_reply(
                                token, chat_id, f"Q handler #{kill_q_arg} killed.",
                                reply_to_message_id=message_id,
                            )
                        else:
                            nums = ", ".join(f"#{e[0]}" for e in alive_q_procs)
                            send_telegram_reply(
                                token, chat_id,
                                f"No /q handler #{kill_q_arg}. Running: {nums}",
                                reply_to_message_id=message_id,
                            )
                    else:
                        # kill_q_arg == "all"
                        if len(alive_q_procs) > 1:
                            # Require specifying number when multiple running
                            nums = ", ".join(f"#{e[0]}" for e in alive_q_procs)
                            send_telegram_reply(
                                token, chat_id,
                                f"Multiple /q running ({nums}). Specify number: /kill_q N",
                                reply_to_message_id=message_id,
                            )
                        else:
                            alive_q_procs[0][1].terminate()
                            alive_q_procs[0][1].join(timeout=10)
                            q_procs = [e for e in q_procs if e[0] != alive_q_procs[0][0]]
                            send_telegram_reply(
                                token, chat_id, f"Q handler #{alive_q_procs[0][0]} killed.",
                                reply_to_message_id=message_id,
                            )
                    continue

                kill_self_arg = parse_kill_self_command(text)
                if kill_self_arg is not None:
                    cmd_log.log_simple_command("/kill_self", text, message_id, user_id)
                    alive_self_procs = [e for e in self_procs if e[1].is_alive()]
                    if not alive_self_procs:
                        send_telegram_reply(
                            token, chat_id, "No /self handlers running.",
                            reply_to_message_id=message_id,
                        )
                    elif isinstance(kill_self_arg, int):
                        # Kill specific request by number
                        target = [e for e in alive_self_procs if e[0] == kill_self_arg]
                        if target:
                            target[0][1].terminate()
                            target[0][1].join(timeout=10)
                            self_procs = [e for e in self_procs if e[0] != kill_self_arg]
                            send_telegram_reply(
                                token, chat_id, f"Self handler #{kill_self_arg} killed.",
                                reply_to_message_id=message_id,
                            )
                        else:
                            nums = ", ".join(f"#{e[0]}" for e in alive_self_procs)
                            send_telegram_reply(
                                token, chat_id,
                                f"No /self handler #{kill_self_arg}. Running: {nums}",
                                reply_to_message_id=message_id,
                            )
                    else:
                        # kill_self_arg == "all"
                        if len(alive_self_procs) > 1:
                            # Require specifying number when multiple running
                            nums = ", ".join(f"#{e[0]}" for e in alive_self_procs)
                            send_telegram_reply(
                                token, chat_id,
                                f"Multiple /self running ({nums}). Specify number: /kill_self N",
                                reply_to_message_id=message_id,
                            )
                        else:
                            alive_self_procs[0][1].terminate()
                            alive_self_procs[0][1].join(timeout=10)
                            self_procs = [e for e in self_procs if e[0] != alive_self_procs[0][0]]
                            send_telegram_reply(
                                token, chat_id, f"Self handler #{alive_self_procs[0][0]} killed.",
                                reply_to_message_id=message_id,
                            )
                    continue

                if parse_status_command(text):
                    cmd_log.log_simple_command("/status", text, message_id, user_id)
                    status_text = _format_status(
                        workdir, experiment_proc, experiment_model, q_procs, self_procs, current_experiment_slug, args.profile,
                    )
                    send_telegram_reply_html(
                        token, chat_id, status_text,
                        reply_to_message_id=message_id,
                    )
                    continue

                if parse_restart_command(text):
                    cmd_log.log_simple_command("/restart", text, message_id, user_id)
                    send_telegram_reply(
                        token,
                        chat_id,
                        "Restarting… (supervisor will start the bot again).",
                        reply_to_message_id=message_id,
                    )
                    logger.info("Restart requested via /restart, exiting with code %s", RESTART_EXIT_CODE)
                    sys.exit(RESTART_EXIT_CODE)

                stage_to_disable = parse_disable_stage_command(text)
                if stage_to_disable is not None:
                    cmd_log.log_simple_command("/disable_stage", text, message_id, user_id)
                    stage_lower = stage_to_disable.strip().lower()
                    if stage_lower not in ALL_STAGES:
                        send_telegram_reply(
                            token,
                            chat_id,
                            f"Unknown stage: {stage_to_disable!r}. Use /list_stages to see valid stages.",
                            reply_to_message_id=message_id,
                        )
                    else:
                        bot_state = _load_bot_state_full(workdir)
                        disabled = list(bot_state.get("disabled_stages") or [])
                        if stage_lower not in disabled:
                            disabled.append(stage_lower)
                            _save_bot_state(workdir, disabled_stages=disabled)
                        send_telegram_reply(
                            token,
                            chat_id,
                            f"Stage '{stage_lower}' disabled. It will be skipped on the next pipeline run.",
                            reply_to_message_id=message_id,
                        )
                    continue

                stage_to_enable = parse_enable_stage_command(text)
                if stage_to_enable is not None:
                    cmd_log.log_simple_command("/enable_stage", text, message_id, user_id)
                    stage_lower = stage_to_enable.strip().lower()
                    if stage_lower not in ALL_STAGES:
                        send_telegram_reply(
                            token,
                            chat_id,
                            f"Unknown stage: {stage_to_enable!r}. Use /list_stages to see valid stages.",
                            reply_to_message_id=message_id,
                        )
                    else:
                        bot_state = _load_bot_state_full(workdir)
                        disabled = list(bot_state.get("disabled_stages") or [])
                        if stage_lower in disabled:
                            disabled.remove(stage_lower)
                            _save_bot_state(workdir, disabled_stages=disabled)
                            send_telegram_reply(
                                token,
                                chat_id,
                                f"Stage '{stage_lower}' enabled. It will run on the next pipeline run.",
                                reply_to_message_id=message_id,
                            )
                        else:
                            send_telegram_reply(
                                token,
                                chat_id,
                                f"Stage '{stage_lower}' is not disabled (already enabled).",
                                reply_to_message_id=message_id,
                            )
                    continue

                if parse_list_stages_command(text):
                    cmd_log.log_simple_command("/list_stages", text, message_id, user_id)
                    bot_state = _load_bot_state_full(workdir)
                    disabled_set = set(bot_state.get("disabled_stages") or [])
                    lines = ["Pipeline stages (* = disabled):"]
                    for name in ALL_STAGES:
                        mark = " (*)" if name in disabled_set else ""
                        lines.append(f"  {name}{mark}")
                    send_telegram_reply(
                        token,
                        chat_id,
                        "\n".join(lines),
                        reply_to_message_id=message_id,
                    )
                    continue

                jobs_list_args = parse_jobs_list_command(text)
                if jobs_list_args is not None:
                    cmd_log.log_simple_command("/jobs_list", text, message_id, user_id)
                    limit, filter_str = jobs_list_args
                    ok, result = _fetch_jobs_list(args.profile, limit, filter_str)
                    if not ok:
                        send_telegram_reply(
                            token,
                            chat_id,
                            result,
                            reply_to_message_id=message_id,
                        )
                    else:
                        # Send as markdown table (will be rendered as image by send_telegram_reply_markdown)
                        send_telegram_reply_markdown(
                            token,
                            chat_id,
                            result,
                            reply_to_message_id=message_id,
                            highlight_max=False,
                        )
                    continue

                if parse_gpus_command(text):
                    cmd_log.log_simple_command("/gpus", text, message_id, user_id)
                    ok, result = _fetch_gpu_instance_types(args.profile)
                    if not ok:
                        send_telegram_reply(
                            token,
                            chat_id,
                            result,
                            reply_to_message_id=message_id,
                        )
                    else:
                        # Send as markdown table (will be rendered as image)
                        send_telegram_reply_markdown(
                            token,
                            chat_id,
                            result,
                            reply_to_message_id=message_id,
                            highlight_max=False,
                        )
                    continue

                if parse_s3_backup_command(text):
                    cmd_log.log_simple_command("/s3_backup", text, message_id, user_id)
                    state = _ensure_state_for_slug(workdir, current_experiment_slug)
                    running_backups = _collect_running_s3_backups(state)
                    if running_backups:
                        pids = [str(b.get("pid", "?")) for b in running_backups]
                        send_telegram_reply(
                            token,
                            chat_id,
                            f"Backup already running (pid={', '.join(pids)}). "
                            "Use /kill_s3_backup to stop it first.",
                            reply_to_message_id=message_id,
                        )
                        continue
                    pid, cmd, s3_uri = _start_s3_backup(
                        workdir, current_experiment_slug, python_executable
                    )
                    s3_dir = s3_uri.rsplit("/", 1)[0] + "/"
                    state.s3_backups.append(
                        {
                            "pid": pid,
                            "command": cmd,
                            "s3_uri": s3_uri,
                            "s3_dir": s3_dir,
                            "started_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    state.save(workdir)
                    send_telegram_reply(
                        token,
                        chat_id,
                        "Started detached S3 backup process.\n"
                        f"pid={pid}\n"
                        f"directory={s3_dir}\n"
                        f"target={s3_uri}\n"
                        f"cmd={cmd}",
                        reply_to_message_id=message_id,
                    )
                    continue

                if parse_kill_s3_bakup_command(text):
                    cmd_log.log_simple_command("/kill_s3_backup", text, message_id, user_id)
                    state = _ensure_state_for_slug(workdir, current_experiment_slug)
                    _collect_running_s3_backups(state)
                    killed, alive = _kill_s3_backups(state)
                    state.s3_backups = []
                    state.save(workdir)
                    msg = f"S3 backup processes killed: {killed}."
                    if alive:
                        msg += f"\nStill alive: {', '.join(str(x) for x in alive)}"
                    send_telegram_reply(
                        token,
                        chat_id,
                        msg,
                        reply_to_message_id=message_id,
                    )
                    continue

                if parse_s3_backup_list_command(text):
                    cmd_log.log_simple_command("/s3_backup_list", text, message_id, user_id)
                    ok, msg = _list_s3_backups(current_experiment_slug, python_executable)
                    send_telegram_reply(
                        token,
                        chat_id,
                        msg,
                        reply_to_message_id=message_id,
                    )
                    continue

                question = parse_q_command(text)
                if question is not None:
                    # Check for duplicate running q command with same description
                    alive_q_procs = [e for e in q_procs if e[1].is_alive()]
                    duplicate = next((e for e in alive_q_procs if e[2] == question), None)
                    if duplicate:
                        send_telegram_reply(
                            token, chat_id,
                            f"Q handler #{duplicate[0]} is already running with the same query. "
                            "Wait for it to finish or use /kill_q to stop it first.",
                            reply_to_message_id=message_id,
                        )
                        continue
                    set_message_reaction(token, chat_id, message_id)
                    q_counter += 1
                    logger.info("Received /q #%d: %s", q_counter, question[:200])
                    _state = PipelineState.load(workdir)
                    _model = _state.claude_model if (_state and _state.experiment_slug == current_experiment_slug) else "sonnet"
                    proc = multiprocessing.Process(
                        target=run_q_worker,
                        args=(
                            workdir,
                            python_executable,
                            question,
                            message_id,
                            token,
                            chat_id,
                            _model,
                            user_id,
                        ),
                    )
                    proc.start()
                    q_procs.append((q_counter, proc, question, message_id, _model))
                    continue

                self_query = parse_self_command(text)
                if self_query is not None:
                    # Check for duplicate running self command with same description
                    alive_self_procs = [e for e in self_procs if e[1].is_alive()]
                    duplicate = next((e for e in alive_self_procs if e[2] == self_query), None)
                    if duplicate:
                        send_telegram_reply(
                            token, chat_id,
                            f"Self handler #{duplicate[0]} is already running with the same query. "
                            "Wait for it to finish or use /kill_self to stop it first.",
                            reply_to_message_id=message_id,
                        )
                        continue
                    set_message_reaction(token, chat_id, message_id)
                    self_counter += 1
                    logger.info("Received /self #%d: %s", self_counter, self_query[:200])
                    _state = PipelineState.load(workdir)
                    _model = _state.claude_model if (_state and _state.experiment_slug == current_experiment_slug) else "sonnet"
                    proc = multiprocessing.Process(
                        target=run_self_worker,
                        args=(
                            workdir,
                            python_executable,
                            self_query,
                            message_id,
                            token,
                            chat_id,
                            _model,
                            user_id,
                        ),
                    )
                    proc.start()
                    self_procs.append((self_counter, proc, self_query, message_id, _model))
                    continue

                desc = parse_experiment_changes_command(text)
                if desc is not None:
                    cmd_log.log_simple_command("/experiment_changes", text, message_id, user_id)
                    set_message_reaction(token, chat_id, message_id)
                    logger.info("Received /experiment_changes: %s", desc[:200])
                    if experiment_proc is not None and experiment_proc.is_alive():
                        if update_queue is not None:
                            update_queue.put({
                                "type": "experiment_changes",
                                "desc": desc,
                                "message_id": message_id,
                                "user_id": user_id,
                            })
                        send_telegram_reply(
                            token, chat_id,
                            "Update queued for running pipeline.",
                            reply_to_message_id=message_id,
                        )
                    else:
                        update_queue = multiprocessing.Queue()
                        _state = PipelineState.load(workdir)
                        _model = _state.claude_model if (_state and _state.experiment_slug == current_experiment_slug) else "sonnet"
                        experiment_model = _model  # Track model used by experiment worker
                        experiment_proc = multiprocessing.Process(
                            target=run_experiment_worker,
                            args=(
                                workdir,
                                python_executable,
                                current_experiment_slug,
                                desc,
                                args.experiment_goal,
                                args.profile,
                                args.poll_interval,
                                args.job_timeout,
                                args.max_retries,
                                update_queue,
                                token,
                                chat_id,
                                False,  # resume_from_state: new /experiment_changes
                                _model,
                            ),
                        )
                        experiment_proc.start()
                    continue


def main() -> None:
    print("dotenv from", Path(__file__).parent / ".env")
    dotenv.load_dotenv(dotenv_path=Path(__file__).parent / ".env")

    asyncio.run(async_main())

    # Flush Langfuse so short-lived runs send all traces
    lf = _langfuse()
    if lf is not None:
        try:
            lf.flush()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
