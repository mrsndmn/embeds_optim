"""ReviewStage — agent reviews recent code changes before launching jobs."""

from __future__ import annotations

from ..base import (
    PipelineContext,
    PipelineStage,
    StageResult,
    StageStatus,
    parse_stage_verdict,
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

        verdict, issues = parse_stage_verdict(
            response,
            fail_keywords=("blocker", "blocking issue", "must fix", "critical bug"),
            pass_keywords=("approved", "looks good", "lgtm", "no issues", "fixed"),
            log_action=ctx.log_action,
        )

        if verdict == "fail":
            issue_summary = "; ".join(issues) if issues else "unspecified blockers"
            return StageResult(
                status=StageStatus.FAILED,
                message=f"Review found blockers for {slug}: {issue_summary}",
                output=response,
                final_output=final_output,
                extra={"experiment_slug": slug, "issues": issues},
            )

        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"Review passed for {slug}",
            output=response,
            final_output=final_output,
            extra={"experiment_slug": slug},
        )
