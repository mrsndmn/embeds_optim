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
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import dotenv

from .agent import AgentHelper, _langfuse
from .base import (
    PipelineContext,
    PipelineState,
    PipelineStage,
    StageStatus,
    setup_logging,
)
from .job_tracker import JobTracker
from .pipeline import ResearchPipeline
from .telegram_notify import (
    get_telegram_admin_user_ids,
    get_updates,
    HELP_MESSAGE,
    parse_experiment_changes_command,
    parse_help_command,
    parse_q_command,
    send_telegram_reply,
    send_telegram_reply_markdown,
    set_message_reaction,
)
from .stages import (
    AnalysisStage,
    CodingStage,
    EvaluationStage,
    ExperimentPlanningStage,
    HypothesisStage,
    ResultsStage,
    ReviewStage,
    TestingStage,
    TrainingStage,
)

logger = logging.getLogger("pipeline")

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
}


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
        required=True,
        help="Experiment slug. Required for pipeline; used for experiments/<slug>.md and stages.",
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

    if not args.experiment_slug:
        print("error: EXPERIMENT_SLUG is required when not using --debug-job", file=sys.stderr)
        sys.exit(1)

    setup_logging(verbose=args.verbose)

    workdir = os.getcwd()
    workdir = workdir.replace(
        "/mnt/virtual_ai0001053-00054_SR004-nfs2/",
        "/workspace-SR004.nfs2/",
    )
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
        )
        ctx.state = state
        ctx.current_experiment_slug = state.experiment_slug

        stages = [STAGE_MAP[n]() for n in state.stages]
        logger.info("  stages:     %s", " -> ".join([s.name for s in stages]))

        pipeline = ResearchPipeline(stages=stages)
        results = await pipeline.run(ctx)
    else:
        logger.info("\n\nNo changes requested, polling for Telegram commands...")

        # Build context and agent for polling (used by /experiment_changes and /q)
        ctx = PipelineContext(
            workdir=workdir,
            python_executable=python_executable,
            profile=args.profile,
            poll_interval=args.poll_interval,
            job_timeout=args.job_timeout,
            max_retries=args.max_retries,
            experiment_goal=args.experiment_goal,
            experiment_changes="",
        )
        ctx.job_tracker = JobTracker(profile=args.profile)
        ctx.agent = AgentHelper(
            workdir=workdir,
            python_executable=python_executable,
            experiment_changes=ctx.experiment_changes,
        )
        ctx.current_experiment_slug = args.experiment_slug

        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID")
        admin_user_ids = get_telegram_admin_user_ids()
        if admin_user_ids:
            logger.info("Telegram command whitelist: %s", sorted(admin_user_ids))

        try:
            # Prime offset so we only process messages sent after pipeline started
            offset, _ = get_updates(token, chat_id, 0, timeout_sec=0)
            poll_timeout = 30
            while True:
                offset, messages = get_updates(token, chat_id, offset, timeout_sec=poll_timeout)
                for text, message_id, user_id in messages:
                    if admin_user_ids and str(user_id) not in admin_user_ids:
                        logger.debug("Ignoring message from non-admin user_id=%s", user_id)
                        continue

                    if parse_help_command(text):
                        send_telegram_reply(
                            token, chat_id, HELP_MESSAGE.strip(),
                            reply_to_message_id=message_id,
                        )
                        continue

                    question = parse_q_command(text)
                    if question is not None:
                        set_message_reaction(token, chat_id, message_id)
                        logger.info("Received /q: %s", question[:200])
                        try:
                            response = await ctx.agent.answer_question(
                                question,
                                langfuse_context={"operation": "telegram_q"},
                            )
                            send_telegram_reply_markdown(
                                token, chat_id, response or "(no response)",
                                reply_to_message_id=message_id,
                            )
                        except Exception as exc:
                            logger.exception("Agent /q failed: %s", exc)
                            send_telegram_reply(
                                token, chat_id, f"Error: {exc!s}",
                                reply_to_message_id=message_id,
                            )
                        continue

                    desc = parse_experiment_changes_command(text)
                    if desc is None:
                        continue
                    set_message_reaction(token, chat_id, message_id)
                    logger.info("Received /experiment_changes: %s", desc[:200])
                    ctx.experiment_changes = desc
                    ctx.agent.experiment_changes = desc
                    # Create fresh state for this request so pipeline is resumable
                    stages_resolved = resolve_stages(
                        DEFAULT_STAGES,
                        skip=[],
                        start_from=None,
                    )
                    state_rerun = PipelineState(
                        experiment_slug=ctx.current_experiment_slug or "",
                        experiment_changes=desc,
                        experiment_goal=ctx.experiment_goal or "",
                        stages=[s.name for s in stages_resolved],
                    )
                    state_rerun.save(ctx.workdir)
                    ctx.state = state_rerun
                    stages_rerun = stages_resolved
                    logger.info(
                        "Rerunning all default stages: %s",
                        " -> ".join([s.name for s in stages_rerun]),
                    )
                    pipeline_rerun = ResearchPipeline(stages=stages_rerun)
                    results_rerun = await pipeline_rerun.run(ctx)
                    any_failed = any(
                        r.status == StageStatus.FAILED for r in results_rerun.values()
                    )
                    if any_failed:
                        logger.error("Rerun finished with failures")
                    else:
                        logger.info("Rerun finished successfully")
        finally:
            await ctx.agent.close_session()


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
