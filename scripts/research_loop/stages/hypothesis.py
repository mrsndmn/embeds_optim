"""HypothesisStage — generate experiment hypotheses using the agent."""

from __future__ import annotations

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger


class HypothesisStage(PipelineStage):
    name = "hypothesis"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting hypothesis generation stage")

        # Collect existing results for context (may be empty on first run)
        results_proc = self._run_subprocess(
            [ctx.python_executable, "scripts/results.py"],
            ctx,
        )
        results_so_far = results_proc.stdout if results_proc.returncode == 0 else ""

        goal = ctx.experiment_goal
        if not goal:
            ctx.log_action(
                "No experiment goal provided (--experiment-goal); "
                "agent will work from project context only",
            )
            goal = (
                "Improve model performance on benchmark tasks "
                "(arc, hellaswag, mmlu_pro) via fine-tuning or "
                "architecture modifications."
            )

        response = await ctx.agent.generate_hypothesis(
            goal=goal,
            results_so_far=results_so_far,
        )

        ctx.log_action(f"Hypothesis generation output:\n{response}")

        return StageResult(
            status=StageStatus.SUCCESS,
            message="Hypotheses generated",
            output=response,
            final_output=response,
            extra={"hypotheses_raw": response},
        )
