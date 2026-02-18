"""CodingStage — implement code changes defined in the experiment plan."""

from __future__ import annotations

from ..base import (
    PipelineContext,
    PipelineStage,
    StageResult,
    StageStatus,
    read_experiment_plan,
    logger,
)


class CodingStage(PipelineStage):
    name = "coding"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        slug = ctx.current_experiment_slug
        if not slug:
            # Try to pick up from planning stage result
            planning = ctx.stage_results.get("planning")
            if planning and planning.extra.get("experiment_slug"):
                slug = planning.extra["experiment_slug"]
                ctx.current_experiment_slug = slug

        if not slug:
            ctx.log_action("No experiment slug set — skipping coding stage")
            return StageResult(
                status=StageStatus.SKIPPED,
                message="No experiment slug available",
            )

        plan = read_experiment_plan(ctx.workdir, slug)
        if not plan:
            return StageResult(
                status=StageStatus.FAILED,
                message=f"Experiment plan experiments/{slug}.md not found",
            )

        ctx.log_action(f"Implementing code changes for experiment: {slug}")

        response, final_output = await ctx.agent.implement_experiment(slug)
        ctx.log_action(f"Coding stage output:\n{response}")

        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"Code changes implemented for {slug}",
            output=response,
            final_output=final_output,
            extra={"experiment_slug": slug},
        )
