"""AnalysisStage — agent analyses evaluation results and updates experiment plans."""

from __future__ import annotations

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger


class AnalysisStage(PipelineStage):
    name = "analysis"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting results analysis stage")

        # Collect the results table (may come from a prior results stage
        # or we run results.py again to be sure)
        results_stage = ctx.stage_results.get("results")
        results_table = ""
        if results_stage and results_stage.output.strip():
            results_table = results_stage.output
        else:
            proc = self._run_subprocess(
                [ctx.python_executable, "scripts/results.py"],
                ctx,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                results_table = proc.stdout

        if not results_table.strip():
            ctx.log_action("No results to analyse")
            return StageResult(
                status=StageStatus.SUCCESS,
                message="No evaluation results available for analysis.",
            )

        ctx.log_action(f"Results table for analysis:\n{results_table}")

        slug = ctx.current_experiment_slug
        if not slug:
            return StageResult(
                status=StageStatus.FAILED,
                message="Analysis requires current_experiment_slug (experiment_slug CLI argument).",
            )
        response, final_output = await ctx.agent.analyze_results(
            results_table, experiment_slug=slug
        )
        ctx.log_action(f"Analysis output:\n{response}")

        return StageResult(
            status=StageStatus.SUCCESS,
            message="Results analysed and experiment plans updated",
            output=response,
            final_output=final_output,
            extra={"analysis": response},
        )
