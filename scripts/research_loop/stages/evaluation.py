"""EvaluationStage — launch and track MLS evaluation jobs."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger


class EvaluationStage(PipelineStage):
    name = "evaluation"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting evaluation stage")

        job_names: List[str] = []
        full_output = ""
        launched_jobs: List[Dict[str, Any]] = []

        # Resume: use saved pending_jobs and skip launch
        if ctx.state and ctx.state.pending_jobs and ctx.state.current_stage == "evaluation":
            job_names = list(ctx.state.pending_jobs)
            full_output = "(resumed from previous run; polling saved job list)"
            ctx.log_action(
                f"Resuming: tracking {len(job_names)} evaluation job(s): {job_names}",
            )
        else:
            # 1. Launch evaluation jobs (--output json for machine-readable output)
            proc = self._run_subprocess(
                [ctx.python_executable, "scripts/jobs/run_evaluation.py",
                 "--output", "json"],
                ctx,
            )
            # In json mode stdout is the JSON, stderr has human messages
            full_output = proc.stderr + proc.stdout

            if proc.returncode != 0:
                ctx.log_action(
                    f"run_evaluation.py exited with code {proc.returncode}",
                )
                return StageResult(
                    status=StageStatus.FAILED,
                    message=f"run_evaluation.py failed (rc={proc.returncode})",
                    output=full_output,
                )

            # 2. Parse launched jobs from JSON stdout (machine-readable: jobs[] with job_name)
            try:
                data = json.loads(proc.stdout.strip())
                # Prefer "jobs" (same shape as run_training), fallback to "launched_jobs"
                raw_jobs = data.get("jobs", data.get("launched_jobs", []))
                for entry in raw_jobs if isinstance(raw_jobs, list) else []:
                    if not isinstance(entry, dict):
                        continue
                    name = entry.get("job_name") or (entry.get("result") or {}).get("job_name")
                    if name:
                        job_names.append(name)
                    launched_jobs.append(entry)
            except (json.JSONDecodeError, ValueError) as exc:
                ctx.log_action(
                    f"Could not parse evaluation script JSON output: {exc}",
                )

            if not job_names:
                # Maybe jobs were already in queue — check in-progress
                in_progress = ctx.job_tracker.get_in_progress(
                    desc_pattern="*Eval*<PROJECT_SLUG>*",
                )
                if in_progress:
                    job_names = [j["job_name"] for j in in_progress]
                    ctx.log_action(
                        f"No new eval jobs launched, but found "
                        f"{len(job_names)} in-progress eval job(s)",
                    )
                else:
                    ctx.log_action("No evaluation jobs to track")
                    return StageResult(
                        status=StageStatus.SUCCESS,
                        message=(
                            "No evaluation jobs were launched "
                            "(all benchmarks already evaluated?)."
                        ),
                        output=full_output,
                        launched_jobs=launched_jobs,
                    )

            ctx.log_action(
                f"Tracking {len(job_names)} evaluation job(s): {job_names}",
            )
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
            ctx.log_action(f"Evaluation jobs failed: {failed}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"{len(failed)} evaluation job(s) failed",
                succeeded_jobs=succeeded,
                failed_jobs=[
                    {"job_name": jn, **poll_results[jn]} for jn in failed
                ],
                output=full_output,
                launched_jobs=launched_jobs,
            )

        ctx.log_action(
            f"All {len(succeeded)} evaluation job(s) succeeded",
        )
        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"{len(succeeded)} evaluation job(s) completed successfully",
            succeeded_jobs=succeeded,
            output=full_output or str(succeeded),
            launched_jobs=launched_jobs,
        )
