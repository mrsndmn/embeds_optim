"""TrainingStage — launch and track MLS training jobs."""

from __future__ import annotations

from typing import Any, Dict, List

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger


class TrainingStage(PipelineStage):
    name = "training"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting training stage")

        # 1. Launch training jobs via the existing script
        proc = self._run_subprocess(
            [ctx.python_executable, "scripts/jobs/run_training.py"],
            ctx,
        )
        full_output = proc.stdout + proc.stderr

        if proc.returncode != 0:
            ctx.log_action(f"run_training.py exited with code {proc.returncode}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"run_training.py failed (rc={proc.returncode})",
                output=full_output,
            )

        # 2. Discover in-progress training jobs (by description pattern)
        in_progress = ctx.job_tracker.get_in_progress(
            desc_pattern="*<PROJECT_SLUG>*",
        )
        # Exclude evaluation jobs (they contain "Eval")
        training_jobs = [
            j for j in in_progress
            if "Eval " not in j.get("job_desc", "")
        ]

        if not training_jobs:
            ctx.log_action("No training jobs in progress — nothing to wait for")
            return StageResult(
                status=StageStatus.SUCCESS,
                message="No training jobs were launched or all already finished.",
                output=full_output,
            )

        job_names = [j["job_name"] for j in training_jobs]
        ctx.log_action(f"Tracking {len(job_names)} training job(s): {job_names}")

        # 3. Poll until completion
        poll_results = ctx.job_tracker.poll_jobs(
            job_names,
            poll_interval=ctx.poll_interval,
            timeout=ctx.job_timeout,
        )

        succeeded = [jn for jn, r in poll_results.items() if r["success"]]
        failed = [jn for jn, r in poll_results.items() if not r["success"]]

        if failed:
            ctx.log_action(f"Training jobs failed: {failed}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"{len(failed)} training job(s) failed",
                succeeded_jobs=succeeded,
                failed_jobs=[
                    {"job_name": jn, **poll_results[jn]} for jn in failed
                ],
                output=full_output,
            )

        ctx.log_action(f"All {len(succeeded)} training job(s) succeeded")
        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"{len(succeeded)} training job(s) completed successfully",
            succeeded_jobs=succeeded,
            output=full_output,
        )
