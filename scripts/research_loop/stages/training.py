"""TrainingStage — launch and track MLS training jobs."""

from __future__ import annotations

import time
import json
from typing import Any, Dict, List, Optional

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger

TRAINING_JOBS_JSON_MARKER = "__TRAINING_JOBS_JSON__"


def _parse_launched_jobs_from_output(output: str) -> Optional[List[Dict[str, Any]]]:
    """Extract machine-readable jobs list from run_training.py output. Returns None if not found."""
    if TRAINING_JOBS_JSON_MARKER not in output:
        return None
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == TRAINING_JOBS_JSON_MARKER and i + 1 < len(lines):
            try:
                data = json.loads(lines[i + 1])
                jobs = data.get("jobs")
                if isinstance(jobs, list):
                    return jobs
            except (json.JSONDecodeError, TypeError):
                pass
            return None
    return None


class TrainingStage(PipelineStage):
    name = "training"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting training stage")

        job_names: List[str] = []
        full_output = ""
        training_jobs: Optional[List[Dict[str, Any]]] = None

        # Resume: use saved pending_jobs and skip launch
        if ctx.state and ctx.state.pending_jobs and ctx.state.current_stage == "training":
            job_names = list(ctx.state.pending_jobs)
            full_output = "(resumed from previous run; polling saved job list)"
            ctx.log_action(f"Resuming: tracking {len(job_names)} training job(s): {job_names}")
        else:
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

            # 2. Get job names to poll: from machine-readable JSON, or fallback to in-progress discovery
            training_jobs = _parse_launched_jobs_from_output(full_output)
            if training_jobs is not None:
                job_names = [j["job_name"] for j in training_jobs if j.get("job_name")]
            else:
                time.sleep(60)  # wait to avoid race conditions
                in_progress = ctx.job_tracker.get_in_progress(
                    desc_pattern="*<PROJECT_SLUG>*",
                )
                training_jobs = [
                    j for j in in_progress
                    if "Eval " not in j.get("job_desc", "")
                ]
                job_names = [j["job_name"] for j in training_jobs]

            if not job_names:
                ctx.log_action("No training jobs in progress — nothing to wait for")
                return StageResult(
                    status=StageStatus.SUCCESS,
                    message="No training jobs were launched or all already finished.",
                    output=full_output,
                )

            ctx.log_action(f"Tracking {len(job_names)} training job(s): {job_names}")
            if ctx.state is not None:
                ctx.state.pending_jobs = list(job_names)
                ctx.state.save(ctx.workdir)

        # 3. Poll until completion (check_interrupt allows mid-pipeline /experiment_changes)
        check_interrupt = getattr(ctx, "check_for_update_or_raise", None)
        poll_results = ctx.job_tracker.poll_jobs(
            job_names,
            poll_interval=ctx.poll_interval,
            timeout=ctx.job_timeout,
            check_interrupt=check_interrupt,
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
            output=full_output or str(succeeded),
        )
