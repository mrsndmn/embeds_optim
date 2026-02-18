"""ReviewStage — agent reviews recent code changes before launching jobs."""

from __future__ import annotations

from ..base import (
    PipelineContext,
    PipelineStage,
    StageResult,
    StageStatus,
    logger,
)


class ReviewStage(PipelineStage):
    name = "review"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        slug = ctx.current_experiment_slug
        if not slug:
            ctx.log_action("No experiment slug set — skipping review stage")
            return StageResult(
                status=StageStatus.SKIPPED,
                message="No experiment slug available",
            )

        ctx.log_action(f"Reviewing changes for experiment: {slug}")

        response, final_output = await ctx.agent.review_changes(slug)
        ctx.log_action(f"Review stage output:\n{response}")

        # Heuristic: look for blocking issues
        lower = response.lower()
        has_blocker = any(
            kw in lower
            for kw in ("blocker", "blocking issue", "must fix", "critical bug")
        )
        has_resolution = any(
            kw in lower
            for kw in ("approved", "looks good", "lgtm", "no issues", "fixed")
        )

        if has_blocker and not has_resolution:
            return StageResult(
                status=StageStatus.FAILED,
                message=f"Review found blockers for {slug}",
                output=response,
                final_output=final_output,
                extra={"experiment_slug": slug},
            )

        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"Review passed for {slug}",
            output=response,
            final_output=final_output,
            extra={"experiment_slug": slug},
        )
