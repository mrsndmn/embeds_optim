"""TestingStage — run sanity checks on implemented experiment changes."""

from __future__ import annotations

from ..base import (
    PipelineContext,
    PipelineStage,
    StageResult,
    StageStatus,
    logger,
)


class TestingStage(PipelineStage):
    name = "testing"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        slug = ctx.current_experiment_slug
        if not slug:
            ctx.log_action("No experiment slug set — skipping testing stage")
            return StageResult(
                status=StageStatus.SKIPPED,
                message="No experiment slug available",
            )

        ctx.log_action(f"Testing changes for experiment: {slug}")

        response, final_output = await ctx.agent.test_changes(slug)
        ctx.log_action(f"Testing stage output:\n{response}")

        # Heuristic: if the agent mentions "FAIL" or "error" prominently,
        # treat as failure so the pipeline retry / debug cycle kicks in.
        lower = response.lower()
        has_failure = any(
            kw in lower
            for kw in ("failed", "error", "traceback", "syntax error")
        )
        # But also check for resolution keywords
        has_resolution = any(
            kw in lower
            for kw in ("fixed", "all passed", "tests pass", "imports ok")
        )

        if has_failure and not has_resolution:
            return StageResult(
                status=StageStatus.FAILED,
                message=f"Tests found issues for {slug}",
                output=response,
                final_output=final_output,
                extra={"experiment_slug": slug},
            )

        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"Tests passed for {slug}",
            output=response,
            final_output=final_output,
            extra={"experiment_slug": slug},
        )
