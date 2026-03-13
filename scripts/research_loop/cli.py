"""CLI argument parsing, stage constants, and stage resolution."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .base import PipelineStage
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


def build_args() -> argparse.Namespace:
    """Parse CLI arguments for the research loop."""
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

    # Multi-project configuration
    parser.add_argument(
        "--projects-file",
        default=None,
        help=(
            "Path to projects.yaml or projects.json file defining all projects. "
            "If not provided, checks for projects.yaml in script directory or RL_PROJECTS_FILE env var. "
            "If no projects file exists, falls back to single-project mode from env vars."
        ),
    )
    parser.add_argument(
        "--project",
        default=None,
        help=(
            "Select a single project from projects file (for CLI pipeline mode). "
            "Use project ID (e.g. 'embeds_optim'). "
            "If not specified in Telegram mode, all projects are managed. "
            "If not specified in CLI mode, uses the only project or fails if multiple exist."
        ),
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
