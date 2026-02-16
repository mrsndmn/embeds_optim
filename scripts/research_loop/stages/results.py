"""ResultsStage — collect evaluation results table."""

from __future__ import annotations

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger


class ResultsStage(PipelineStage):
    name = "results"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting results stage")

        proc = self._run_subprocess(
            [ctx.python_executable, "scripts/results.py"],
            ctx,
        )

        results_table = proc.stdout
        full_output = proc.stdout + proc.stderr

        if proc.returncode != 0:
            ctx.log_action(
                f"results.py exited with code {proc.returncode}",
            )
            return StageResult(
                status=StageStatus.FAILED,
                message=f"results.py failed (rc={proc.returncode})",
                output=full_output,
            )

        if not results_table.strip():
            ctx.log_action(
                "results.py produced no output (no checkpoints found?)",
            )
            return StageResult(
                status=StageStatus.SUCCESS,
                message="No evaluation results found yet.",
                output=full_output,
            )

        ctx.log_action(f"Results table:\n{results_table}")

        return StageResult(
            status=StageStatus.SUCCESS,
            message="Results collected",
            output=results_table,
        )
