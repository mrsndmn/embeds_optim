"""TrainingStage — launch and track MLS training jobs."""

from __future__ import annotations

import time
import json
import subprocess
from typing import Any, Dict, List, Optional

from mls.manager.job.utils import FINAL_JOB_STATUSES, SUCCESS_JOB_STATUSES

from ..base import PipelineContext, PipelineStage, StageResult, StageStatus, logger
from ..config import get_config
from ..telegram_notify import send_telegram_reply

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

    @staticmethod
    def _notify_telegram(ctx: PipelineContext, text: str) -> None:
        if not (ctx.telegram_token and ctx.telegram_chat_id):
            return
        send_telegram_reply(ctx.telegram_token, ctx.telegram_chat_id, text)

    @staticmethod
    def _git_head(ctx: PipelineContext) -> str:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=ctx.workdir,
        )
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()

    @staticmethod
    def _git_status_porcelain(ctx: PipelineContext) -> str:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            cwd=ctx.workdir,
        )
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()

    def _run_training(self, ctx: PipelineContext) -> subprocess.CompletedProcess:
        return self._run_subprocess(
            [ctx.python_executable, "scripts/jobs/run_training.py"],
            ctx,
        )

    def _description_filter(self, ctx: PipelineContext) -> str:
        cfg = ctx.config
        return cfg.job_desc_pattern(ctx.current_experiment_slug or "")

    def _get_jobs_table(self, ctx: PipelineContext) -> str:
        desc_filter = self._description_filter(ctx)
        proc = self._run_subprocess(
            [
                ctx.config.mls_bin,
                "job",
                "table",
                "--limit",
                "10",
                "--description",
                desc_filter,
                "--profile",
                ctx.profile,
            ],
            ctx,
        )
        return (proc.stdout or "") + (proc.stderr or "")

    def _kill_jobs(self, ctx: PipelineContext, job_names: List[str]) -> None:
        for job_name in job_names:
            proc = self._run_subprocess(
                [
                    ctx.config.mls_bin,
                    "job",
                    "kill",
                    job_name,
                    "--profile",
                    ctx.profile,
                ],
                ctx,
            )
            if proc.returncode == 0:
                ctx.log_action(f"Stopped job: {job_name}")
            else:
                ctx.log_action(
                    f"Failed to stop job {job_name} (rc={proc.returncode})",
                )

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting training stage")

        # Existing pending jobs when resuming this stage
        existing = (
            list(ctx.state.pending_jobs)
            if (
                ctx.state
                and ctx.state.pending_jobs
                and ctx.state.current_stage == "training"
            )
            else []
        )

        # 1. Always run training script (idempotent: may skip already-run jobs)
        proc = self._run_training(ctx)
        full_output = proc.stdout + proc.stderr

        if proc.returncode != 0:
            ctx.log_action(f"run_training.py exited with code {proc.returncode}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"run_training.py failed (rc={proc.returncode})",
                output=full_output,
            )

        # 2. Get job names from this run, then merge with existing
        new_from_script: List[str] = []
        training_jobs = _parse_launched_jobs_from_output(full_output)
        if training_jobs is not None:
            new_from_script = [j["job_name"] for j in training_jobs if j.get("job_name")]
        else:
            time.sleep(60)
            in_progress = ctx.job_tracker.get_in_progress(
                desc_pattern=ctx.config.training_fallback_desc_pattern(),
            )
            training_jobs = [
                j for j in in_progress
                if "Eval " not in j.get("job_desc", "")
            ]
            new_from_script = [j["job_name"] for j in training_jobs]

        # If new jobs were launched, use only those (don't track old failed jobs from previous attempts)
        # If no new jobs, fall back to existing (resuming a poll that was interrupted)
        if new_from_script:
            job_names = new_from_script
        else:
            job_names = existing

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

        # 3. Poll until completion with fail-fast behavior:
        #    run debug immediately when first job fails.
        check_interrupt = getattr(ctx, "check_for_update_or_raise", None)
        poll_results: Dict[str, Dict[str, Any]] = {}
        remaining = set(job_names)
        succeeded: List[str] = []
        start = time.monotonic()

        while remaining:
            elapsed = time.monotonic() - start
            if elapsed > ctx.job_timeout:
                raise TimeoutError(
                    f"Timed out after {ctx.job_timeout}s waiting for jobs: {sorted(remaining)}",
                )

            for job_name in list(remaining):
                try:
                    info = ctx.job_tracker.get_status(job_name)
                except Exception as exc:
                    logger.warning("Error fetching status for %s: %s", job_name, exc)
                    continue

                status = info.get("status", "")
                if status not in FINAL_JOB_STATUSES:
                    continue

                success = status in SUCCESS_JOB_STATUSES
                poll_results[job_name] = {"status": status, "success": success}
                remaining.discard(job_name)

                if success:
                    succeeded.append(job_name)
                    continue

                # Fail-fast: debug right away on first failed training job.
                failed_job_name = job_name
                ctx.log_action(
                    f"Training job failed (fail-fast): {failed_job_name} status={status}",
                )

                logs = ""
                try:
                    logs = ctx.job_tracker.get_logs(failed_job_name)
                except Exception as exc:
                    logs = f"(could not fetch logs: {exc})"

                head_before = self._git_head(ctx)
                status_before = self._git_status_porcelain(ctx)
                debug_response = ""
                try:
                    debug_response, _ = await ctx.agent.debug_failure(
                        stage_name=self.name,
                        job_name=failed_job_name,
                        logs=logs or full_output,
                        context=f"Immediate fail-fast debug from training stage.\n\nStage output:\n{full_output}",
                    )
                    ctx.log_action(f"Agent debug response:\n{debug_response}")
                    self._notify_telegram(
                        ctx,
                        (
                            f"Training fail-fast debug output\n"
                            f"Failed job: {failed_job_name}\n"
                            f"Status: {status}\n\n"
                            f"{debug_response or '(empty response)'}"
                        ),
                    )
                except Exception as exc:
                    ctx.log_action(f"Immediate debug failed: {exc}")

                head_after = self._git_head(ctx)
                status_after = self._git_status_porcelain(ctx)
                # Use agent decision for code-change + impact analysis to get
                # exact restart/keep job split.
                jobs_table = self._get_jobs_table(ctx)
                ctx.log_action(
                    "Recent jobs table (filtered by description):\n"
                    f"{jobs_table}",
                )

                desc_pattern = f"*{self._description_filter(ctx)}*"
                in_progress = ctx.job_tracker.get_in_progress(
                    desc_pattern=desc_pattern,
                )

                decision = {
                    "code_changed": False,
                    "affects_running_jobs": False,
                    "restart_jobs": [],
                    "keep_jobs": [],
                    "reason": "",
                }
                try:
                    decision = await ctx.agent.decide_training_job_impact(
                        failed_job_name=failed_job_name,
                        failed_job_status=status,
                        debug_response=debug_response,
                        git_head_before=head_before,
                        git_head_after=head_after,
                        git_status_before=status_before,
                        git_status_after=status_after,
                        in_progress_jobs=in_progress,
                        jobs_table_text=jobs_table,
                    )
                except Exception as exc:
                    ctx.log_action(f"Impact decision failed, fallback will be used: {exc}")
                    fallback_code_changed = (head_before != head_after) or (
                        status_before != status_after
                    )
                    in_progress_names = sorted(
                        {j.get("job_name", "") for j in in_progress if j.get("job_name")},
                    )
                    decision = {
                        "code_changed": fallback_code_changed,
                        "affects_running_jobs": bool(in_progress_names) if fallback_code_changed else False,
                        "restart_jobs": in_progress_names if fallback_code_changed else [],
                        "keep_jobs": [] if fallback_code_changed else in_progress_names,
                        "reason": "Fallback impact decision due to agent error",
                    }

                code_changed = bool(decision.get("code_changed", False))
                restart_jobs = list(decision.get("restart_jobs", []))
                keep_jobs = list(decision.get("keep_jobs", []))
                affects_running_jobs = bool(decision.get("affects_running_jobs", False))
                reason = str(decision.get("reason", "")).strip()

                ctx.log_action(
                    "Impact decision: "
                    f"code_changed={code_changed}, affects_running_jobs={affects_running_jobs}, "
                    f"restart_jobs={restart_jobs}, keep_jobs={keep_jobs}, reason={reason or '-'}",
                )
                self._notify_telegram(
                    ctx,
                    (
                        f"Training impact decision\n"
                        f"Failed job: {failed_job_name}\n"
                        f"Status: {status}\n"
                        f"code_changed={code_changed}\n"
                        f"affects_running_jobs={affects_running_jobs}\n"
                        f"restart_jobs={restart_jobs}\n"
                        f"keep_jobs={keep_jobs}\n"
                        f"reason={reason or '-'}"
                    ),
                )

                if code_changed and affects_running_jobs and restart_jobs:
                    ctx.log_action(
                        f"Stopping selected affected jobs: {restart_jobs}",
                    )
                    self._kill_jobs(ctx, restart_jobs)
                    remaining = {jn for jn in remaining if jn not in set(restart_jobs)}

                    relaunch_proc = self._run_training(ctx)
                    relaunch_output = relaunch_proc.stdout + relaunch_proc.stderr
                    full_output += "\n\n[relaunch]\n" + relaunch_output
                    if relaunch_proc.returncode != 0:
                        return StageResult(
                            status=StageStatus.FAILED,
                            message=f"run_training.py relaunch failed (rc={relaunch_proc.returncode})",
                            succeeded_jobs=succeeded,
                            failed_jobs=[{"job_name": failed_job_name, "status": status, "success": False}],
                            output=full_output,
                            extra={"debug_already_ran": True},
                        )

                    relaunch_jobs = _parse_launched_jobs_from_output(relaunch_output) or []
                    relaunch_job_names = [
                        j["job_name"] for j in relaunch_jobs if j.get("job_name")
                    ]
                    if relaunch_job_names:
                        remaining.update(
                            jn for jn in relaunch_job_names if jn not in poll_results
                        )
                        if ctx.state is not None:
                            ctx.state.pending_jobs = succeeded + sorted(remaining)
                            ctx.state.save(ctx.workdir)
                    else:
                        ctx.log_action(
                            "Relaunch did not report new jobs; continuing with currently tracked jobs",
                        )
                    break

                # No restart decision: fail this attempt and let retry logic continue.
                return StageResult(
                    status=StageStatus.FAILED,
                    message=(
                        "Training job failed; fail-fast debug completed; "
                        f"restart decision: restart={restart_jobs}, keep={keep_jobs}"
                    ),
                    succeeded_jobs=succeeded,
                    failed_jobs=[
                        {
                            "job_name": failed_job_name,
                            "status": status,
                            "success": False,
                        },
                    ],
                    output=full_output,
                    extra={"debug_already_ran": True},
                )

            if remaining:
                if check_interrupt is not None:
                    check_interrupt()
                time.sleep(max(1, int(ctx.poll_interval)))

        ctx.log_action(f"All {len(succeeded)} training job(s) succeeded")
        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"{len(succeeded)} training job(s) completed successfully",
            succeeded_jobs=succeeded,
            output=full_output or str(succeeded),
        )
