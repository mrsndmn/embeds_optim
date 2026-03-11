"""ReflectionStage — bot analyses its own pipeline code and last run, proposes improvements.

No code changes are made during this stage. Output is a structured proposal only.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger


class ReflectionStage(PipelineStage):
    name = "reflection"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting pipeline reflection stage")

        state = ctx.state
        state_summary = ""
        if state is not None:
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
            state_summary = "\n".join(parts)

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
