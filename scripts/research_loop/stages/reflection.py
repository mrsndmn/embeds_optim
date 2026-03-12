"""ReflectionStage — bot analyses its own pipeline code and last run, proposes improvements.

No code changes are made during this stage. Output is a structured proposal only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ..base import PipelineContext, PipelineStage, PipelineState, StageResult, StageStatus, logger


class ReflectionStage(PipelineStage):
    name = "reflection"

    def _build_state_summary_from_current(self, state: PipelineState) -> str:
        """Build a summary from the current live state (if stages ran this time)."""
        parts = [
            f"Experiment: {state.experiment_slug}",
            f"Experiment changes: {state.experiment_changes!r}",
            f"Stages run: {', '.join(state.stages)}",
            f"Completed stages: {', '.join(state.completed_stages)}",
        ]
        if state.pending_jobs:
            parts.append(f"Pending jobs: {', '.join(state.pending_jobs)}")
        # Include per-stage summaries
        for stage_name, stage_data in state.completed_stages.items():
            if isinstance(stage_data, dict):
                status = stage_data.get("status", "?")
                msg = stage_data.get("message", "")
                summary = f"  {stage_name}: {status}"
                if msg:
                    summary += f" — {msg[:200]}"
                parts.append(summary)
        return "\n".join(parts)

    def _build_state_summary_from_history(self, run_summary: Dict[str, Any]) -> str:
        """Build a summary from an archived run in the history file."""
        parts = [
            f"Experiment: {run_summary.get('experiment_slug', 'unknown')}",
            f"Experiment changes: {run_summary.get('experiment_changes', '')!r}",
            f"Stages run: {', '.join(run_summary.get('stages', []))}",
            f"Completed stages: {', '.join(run_summary.get('completed_stages', {}).keys())}",
            f"Started at: {run_summary.get('started_at', 'unknown')}",
            f"Updated at: {run_summary.get('updated_at', 'unknown')}",
        ]
        # Include per-stage summaries
        for stage_name, stage_data in run_summary.get("completed_stages", {}).items():
            if isinstance(stage_data, dict):
                status = stage_data.get("status", "?")
                msg = stage_data.get("message", "")
                summary = f"  {stage_name}: {status}"
                if msg:
                    summary += f" — {msg[:200]}"
                parts.append(summary)
        return "\n".join(parts)

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting pipeline reflection stage")

        state_summary = ""
        state = ctx.state

        # First, try to use the current run's state (if stages actually ran)
        if state is not None and state.completed_stages:
            state_summary = self._build_state_summary_from_current(state)
            logger.info("Using current run state for reflection (has completed stages)")
        else:
            # No completed stages in current run — load from run history
            logger.info("Current run has no completed stages; loading from run history")
            run_history = PipelineState.load_run_history(ctx.workdir)
            if run_history:
                # Use the most recent archived run
                last_run = run_history[-1]
                state_summary = self._build_state_summary_from_history(last_run)
                logger.info(
                    "Loaded last run from history: experiment=%s, %d stages completed",
                    last_run.get("experiment_slug", "unknown"),
                    len(last_run.get("completed_stages", {})),
                )
            else:
                # No history either
                logger.warning("No run history found; reflection will have minimal context")
                if state is not None:
                    state_summary = f"Experiment: {state.experiment_slug}\nExperiment changes: {state.experiment_changes!r}\n(No prior run data available)"
                else:
                    state_summary = "(No pipeline state or run history available)"

        response = await ctx.agent.reflect_on_pipeline(
            state_summary=state_summary,
            workdir=ctx.workdir,
        )

        ctx.log_action(f"Reflection output:\n{response}")

        return StageResult(
            status=StageStatus.SUCCESS,
            message="Pipeline reflection complete",
            output=response,
            final_output=response,
            extra={"reflection": response},
        )
