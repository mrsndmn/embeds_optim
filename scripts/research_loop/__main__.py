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
from .config import get_config
from .job_tracker import JobTracker
from .pipeline import ResearchPipeline
from .project_config import ProjectConfig, ProjectRegistry

logger = logging.getLogger("pipeline")


def load_or_create_project_registry(args) -> ProjectRegistry:
    """Load ProjectRegistry from file or create virtual single-project registry.

    Priority order:
    1. --projects-file argument
    2. RL_PROJECTS_FILE env var
    3. projects.yaml in script directory
    4. Fallback: create virtual single-project registry from env vars (backward compat)

    Args:
        args: CLI arguments

    Returns:
        ProjectRegistry instance

    Raises:
        SystemExit: If projects file is specified but invalid, or if required env vars
                   are missing in fallback mode
    """
    # Try to find projects file
    projects_file = None

    if args.projects_file:
        # Explicitly provided via CLI
        projects_file = args.projects_file
        logger.info("Using projects file from --projects-file: %s", projects_file)
    elif os.environ.get("RL_PROJECTS_FILE"):
        # From environment variable
        projects_file = os.environ["RL_PROJECTS_FILE"]
        logger.info("Using projects file from RL_PROJECTS_FILE env: %s", projects_file)
    else:
        # Try projects.yaml in script directory
        script_dir = Path(__file__).parent
        default_path = script_dir / "projects.yaml"
        if default_path.exists():
            projects_file = str(default_path)
            logger.info("Found projects.yaml in script directory: %s", projects_file)

    # Load from file if found
    if projects_file:
        try:
            registry = ProjectRegistry.load(projects_file)
            logger.info("Loaded %d projects from %s: %s",
                       len(registry.list_projects()),
                       projects_file,
                       ", ".join(registry.list_projects()))
            return registry
        except Exception as exc:
            logger.error("Failed to load projects file %s: %s", projects_file, exc)
            sys.exit(1)

    # Fallback: create virtual single-project registry from env vars
    logger.info("No projects file found, falling back to single-project mode from env vars")

    # Get required env vars
    telegram_bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")

    if not telegram_bot_token:
        logger.error(
            "TELEGRAM_BOT_TOKEN not set. Either provide --projects-file or set env vars "
            "for single-project mode."
        )
        sys.exit(1)

    if not telegram_chat_id:
        logger.error(
            "TELEGRAM_CHAT_ID not set. Either provide --projects-file or set env vars "
            "for single-project mode."
        )
        sys.exit(1)

    # Create virtual single-project config
    workdir = os.getcwd()
    python_executable = sys.executable
    config = get_config()

    # Use project_slug from config or derive from workdir
    project_id = config.project_slug or Path(workdir).name

    logger.info("Creating virtual single-project registry:")
    logger.info("  project_id: %s", project_id)
    logger.info("  workdir:    %s", workdir)
    logger.info("  chat_id:    %s", telegram_chat_id)

    registry = ProjectRegistry.from_single_project(
        project_id=project_id,
        workdir=workdir,
        telegram_bot_token=telegram_bot_token,
        telegram_chat_id=telegram_chat_id,
        python_executable=python_executable,
        config=config,
    )

    return registry


async def run_debug_job(args, registry: ProjectRegistry) -> None:
    """Download job logs and run agent to debug failure (--debug-job).

    Args:
        args: CLI arguments
        registry: ProjectRegistry (can be single-project from env vars)
    """
    setup_logging(verbose=args.verbose)

    # Select project config
    if args.project:
        try:
            project_config = registry.get(args.project)
        except KeyError:
            logger.error("Project '%s' not found in registry. Available: %s",
                        args.project, ", ".join(registry.list_projects()))
            sys.exit(1)
    else:
        # Auto-select if only one project
        projects = registry.list_projects()
        if len(projects) == 1:
            project_config = registry.get(projects[0])
            logger.info("Auto-selected project: %s", project_config.project_id)
        else:
            logger.error(
                "Multiple projects found. Use --project to select one: %s",
                ", ".join(projects)
            )
            sys.exit(1)

    workdir = project_config.config.remap_path(project_config.workdir)
    python_executable = project_config.python_executable
    job_id = args.debug_job

    logger.info("Debug job mode: job_id=%s", job_id)
    logger.info("  project: %s", project_config.project_id)
    logger.info("  workdir: %s", workdir)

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
        system_prompt_override=project_config.system_prompt_override,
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

    setup_logging(verbose=args.verbose)

    # Load project registry (from file or create virtual single-project from env vars)
    registry = load_or_create_project_registry(args)

    if args.debug_job:
        await run_debug_job(args, registry)
        return

    # Decide mode: CLI pipeline vs Telegram polling
    if args.experiment_changes or args.start_from is not None:
        # CLI pipeline mode: run experiment with specific changes
        logger.info("\n\nCLI pipeline mode: running experiment with changes")

        # Select project config
        if args.project:
            try:
                project_config = registry.get(args.project)
            except KeyError:
                logger.error("Project '%s' not found in registry. Available: %s",
                            args.project, ", ".join(registry.list_projects()))
                sys.exit(1)
        else:
            # Auto-select if only one project
            projects = registry.list_projects()
            if len(projects) == 1:
                project_config = registry.get(projects[0])
                logger.info("Auto-selected project: %s", project_config.project_id)
            else:
                logger.error(
                    "Multiple projects found in CLI mode. Use --project to select one: %s",
                    ", ".join(projects)
                )
                sys.exit(1)

        # Use project config fields
        workdir = project_config.config.remap_path(project_config.workdir)
        python_executable = project_config.python_executable

        # Load or initialize experiment slug
        args.experiment_slug = (args.experiment_slug or "").strip() or load_bot_state(workdir)
        if not args.experiment_slug:
            print(
                "error: No experiment set. Use --experiment_slug SLUG on first run, "
                "or ensure artifacts/research_loop_bot_state.json exists (e.g. after /experiment).",
                file=sys.stderr,
            )
            sys.exit(1)
        save_bot_state(workdir, current_experiment_slug=args.experiment_slug)

        logger.info("Research loop starting")
        logger.info("  project:    %s", project_config.project_id)
        logger.info("  workdir:    %s", workdir)
        logger.info("  experiment: %s", args.experiment_slug)
        logger.info("  python:     %s", python_executable)
        logger.info("  profile:    %s", args.profile)
        logger.info("  poll:       %ds", args.poll_interval)
        logger.info("  timeout:    %ds", args.job_timeout)
        logger.info("  retries:    %d", args.max_retries)
        logger.info("  changes:    %s", args.experiment_changes)

        # Load or create pipeline state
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

        # Create pipeline context with project config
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
            system_prompt_override=project_config.system_prompt_override,
        )
        ctx.state = state
        ctx.current_experiment_slug = state.experiment_slug

        stages = [STAGE_MAP[n]() for n in state.stages]
        logger.info("  stages:     %s", " -> ".join([s.name for s in stages]))

        pipeline = ResearchPipeline(stages=stages)
        results = await pipeline.run(ctx)
    else:
        # Telegram polling mode: manage all projects in registry
        logger.info("\n\nTelegram polling mode: managing %d project(s)", len(registry.list_projects()))
        for proj_id in registry.list_projects():
            proj = registry.get(proj_id)
            logger.info("  - %s (workdir=%s, chat_id=%s)", proj_id, proj.workdir, proj.telegram_chat_id)

        await run_telegram_command_loop(args, registry)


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
