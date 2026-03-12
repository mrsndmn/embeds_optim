#!/usr/bin/env python3
"""Entry-point for the research loop pipeline.

Can be invoked as:
    PYTHONPATH=./src python -m scripts.research_loop [OPTIONS]
    PYTHONPATH=./src python scripts/research_loop.py   [OPTIONS]   (shim)

Debug a specific job (download logs + run agent, no pipeline):
    PYTHONPATH=./src python -m scripts.research_loop --debug-job <job_id>

This module is intentionally thin — it delegates to:
    cli.py             – argument parsing & stage constants
    bot_state.py       – bot state persistence
    workers.py         – child-process workers (experiment, /q, /self)
    commands.py        – Telegram command dispatch loop
    s3_backup.py       – S3 backup management
    mls_queries.py     – MLS job / GPU queries
    status_formatter.py – /status message rendering
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import dotenv

from .agent import AgentHelper, _langfuse
from .base import PipelineContext, PipelineState, setup_logging
from .bot_state import load_bot_state, save_bot_state
from .cli import DEFAULT_STAGES, STAGE_MAP, build_args, resolve_stages
from .commands import run_telegram_command_loop
from .job_tracker import JobTracker
from .pipeline import ResearchPipeline

logger = logging.getLogger("pipeline")


async def run_debug_job(args) -> None:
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
    args.experiment_slug = (args.experiment_slug or "").strip() or load_bot_state(workdir)
    if not args.experiment_slug:
        print(
            "error: No experiment set. Use --experiment_slug SLUG on first run, "
            "or ensure artifacts/research_loop_bot_state.json exists (e.g. after /experiment).",
            file=sys.stderr,
        )
        sys.exit(1)
    save_bot_state(workdir, current_experiment_slug=args.experiment_slug)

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
        await run_telegram_command_loop(args, workdir, python_executable)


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
