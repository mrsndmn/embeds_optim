"""ExperimentPlanningStage — create a detailed experiment plan file."""

from __future__ import annotations

import re

from ..base import (
    PipelineContext,
    PipelineStage,
    StageResult,
    StageStatus,
    list_experiment_plans,
    read_experiment_plan,
    logger,
)


def _extract_first_slug(text: str) -> str:
    """Try to extract an experiment slug from agent output.

    Looks for patterns like:
      - **Name**: `some-slug`
      - Experiment slug: some-slug
      - experiments/some-slug.md
    """
    # Pattern: backtick-wrapped slug
    m = re.search(r"`([a-z0-9][a-z0-9\-_]+)`", text)
    if m:
        return m.group(1)
    # Pattern: experiments/<slug>.md
    m = re.search(r"experiments/([a-z0-9][a-z0-9\-_]+)\.md", text)
    if m:
        return m.group(1)
    return ""


class ExperimentPlanningStage(PipelineStage):
    name = "planning"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting experiment planning stage")

        # Use hypothesis from the previous stage if available
        hypothesis_result = ctx.stage_results.get("hypothesis")
        hypothesis_text = ""
        if hypothesis_result and hypothesis_result.extra.get("hypotheses_raw"):
            hypothesis_text = hypothesis_result.extra["hypotheses_raw"]

        if not hypothesis_text:
            ctx.log_action(
                "No hypothesis output found — agent will plan from goal",
            )
            hypothesis_text = ctx.experiment_goal or "(no specific hypothesis)"

        # Use CLI-provided slug if set; otherwise derive from hypothesis output
        slug = ctx.current_experiment_slug
        if not slug:
            slug = _extract_first_slug(hypothesis_text)
        if not slug:
            slug = "experiment-auto"
        if not ctx.current_experiment_slug:
            ctx.current_experiment_slug = slug

        ctx.log_action(f"Planning experiment with slug: {slug}")

        response, final_output = await ctx.agent.plan_experiment(
            hypothesis=hypothesis_text,
            experiment_slug=slug,
        )

        ctx.log_action(f"Experiment planning output:\n{response}")

        # Verify the plan file was actually created
        plan_content = read_experiment_plan(ctx.workdir, slug)
        if not plan_content:
            ctx.log_action(
                f"WARNING: experiment plan file experiments/{slug}.md "
                f"was not created by the agent",
            )
            return StageResult(
                status=StageStatus.FAILED,
                message=f"Agent did not create experiments/{slug}.md",
                output=response,
                final_output=final_output,
            )

        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"Experiment plan created: experiments/{slug}.md",
            output=response,
            final_output=final_output,
            extra={"experiment_slug": slug},
        )
