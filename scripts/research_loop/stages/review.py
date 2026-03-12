"""ReviewStage — agent reviews recent code changes before launching jobs."""

from __future__ import annotations

import json
import re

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

        # Try to parse structured JSON verdict first
        verdict = None
        issues = []

        # Look for JSON block in response
        json_match = re.search(
            r'```json\s*(\{.*?\})\s*```',
            response,
            re.DOTALL | re.IGNORECASE
        )
        if not json_match:
            # Try without code fence
            json_match = re.search(
                r'\{[\s\n]*"verdict"[\s\n]*:[\s\S]*?\}',
                response,
                re.IGNORECASE
            )

        if json_match:
            try:
                json_str = json_match.group(1) if json_match.lastindex else json_match.group(0)
                data = json.loads(json_str)
                verdict = data.get("verdict", "").lower()
                issues = data.get("issues", [])
                if not isinstance(issues, list):
                    issues = []
                ctx.log_action(f"Parsed structured verdict: {verdict}, issues: {issues}")
            except (json.JSONDecodeError, AttributeError) as e:
                ctx.log_action(f"Failed to parse JSON verdict: {e}")
                verdict = None

        # Fallback to keyword heuristics if no structured verdict found
        if verdict is None:
            ctx.log_action("No structured verdict found, falling back to keyword heuristics")
            lower = response.lower()
            has_blocker = any(
                kw in lower
                for kw in ("blocker", "blocking issue", "must fix", "critical bug")
            )
            has_resolution = any(
                kw in lower
                for kw in ("approved", "looks good", "lgtm", "no issues", "fixed")
            )
            verdict = "fail" if (has_blocker and not has_resolution) else "pass"

        # Determine status based on verdict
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
