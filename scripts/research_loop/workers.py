"""Process workers — entry points for experiment, /q, and /self child processes."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, List, Optional

from .agent import AgentHelper
from .base import PipelineContext, PipelineState, setup_logging
from .bot_state import load_bot_state_full
from .cli import ALL_STAGES, DEFAULT_STAGES, STAGE_MAP, resolve_stages
from .command_log import CommandLog, CommandTimer
from .job_tracker import JobTracker
from .pipeline import ResearchPipeline
from .telegram_notify import (
    send_telegram_reply,
    send_telegram_reply_markdown,
)

logger = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Experiment worker
# ---------------------------------------------------------------------------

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
    bot_state = load_bot_state_full(workdir)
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


# ---------------------------------------------------------------------------
# /q worker
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# /self worker
# ---------------------------------------------------------------------------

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
