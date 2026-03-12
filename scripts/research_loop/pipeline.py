"""ResearchPipeline — orchestrator that runs stages with retry + agent debug."""

from __future__ import annotations

import queue
import logging
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    PipelineContext,
    PipelineStage,
    PipelineState,
    PipelineUpdateInterrupt,
    StageResult,
    StageStatus,
    stage_result_from_dict,
    stage_result_to_dict,
)
from .telegram_notify import send_stage_notification, send_telegram_reply

logger = logging.getLogger("pipeline")


class ResearchPipeline:
    """Run a sequence of ``PipelineStage``s with agent-assisted debugging."""

    def __init__(self, stages: List[PipelineStage]):
        self.stages = stages

    async def _handle_mid_pipeline_update(
        self,
        ctx: PipelineContext,
        update: Dict[str, Any],
        all_results: Dict[str, StageResult],
        last_completed_stage: Optional[str],
    ) -> Tuple[str, str, List[str], str]:
        """Process a mid-pipeline update: call agent to get restart stage, description, pending jobs and their stage."""
        new_changes = (update.get("desc") or "").strip() or ctx.experiment_changes
        completed_names = list(ctx.state.completed_stages.keys()) if ctx.state else []
        state_summary_parts = [
            f"Current experiment_changes: {ctx.experiment_changes!r}",
            f"Completed stages: {', '.join(completed_names)}",
        ]
        if last_completed_stage:
            state_summary_parts.append(f"Last completed stage: {last_completed_stage}")
        if ctx.state and ctx.state.current_stage:
            state_summary_parts.append(f"Current stage (in progress): {ctx.state.current_stage}")
        if ctx.state and ctx.state.pending_jobs:
            state_summary_parts.append(f"Pending jobs: {', '.join(ctx.state.pending_jobs)}")
        state_summary = "\n".join(state_summary_parts)
        restart_from, new_desc, pending_jobs, pending_jobs_stage = await ctx.agent.determine_pipeline_restart(
            state_summary, new_changes, completed_names,
        )
        if ctx.telegram_token and ctx.telegram_chat_id:
            msg = (
                f"Pipeline restart (mid-update)\n"
                f"Restart from stage: {restart_from}\n"
                f"Experiment changes: {new_desc or '—'}"
            )
            if pending_jobs:
                msg += f"\nPending jobs ({pending_jobs_stage}): {', '.join(pending_jobs)}"
            send_telegram_reply(ctx.telegram_token, ctx.telegram_chat_id, msg)
        return (restart_from, new_desc, pending_jobs, pending_jobs_stage)

    async def run(self, ctx: PipelineContext) -> Dict[str, StageResult]:
        all_results: Dict[str, StageResult] = {}
        state = ctx.state

        # Restore completed stage results from state on resume
        if state is not None:
            for name, data in state.completed_stages.items():
                result = stage_result_from_dict(data)
                all_results[name] = result
                ctx.stage_results[name] = result

        for stage in self.stages:
            # Skip stage if already completed successfully/skipped on a previous run
            if state is not None and stage.name in state.completed_stages:
                completed_data = state.completed_stages[stage.name]
                status_val = completed_data.get("status", "")
                if status_val in (StageStatus.SUCCESS.value, StageStatus.SKIPPED.value):
                    result = all_results[stage.name]
                    logger.info("=" * 60)
                    logger.info("STAGE: %s (resumed — already completed)", stage.name)
                    logger.info("=" * 60)
                    logger.info(
                        "Stage '%s' completed: %s — %s",
                        stage.name, result.status.value, result.message,
                    )
                    # Check for mid-pipeline update after resumed stage
                    update = ctx.check_for_update()
                    if update is not None:
                        while ctx.update_queue is not None:
                            try:
                                update = ctx.update_queue.get_nowait()
                            except queue.Empty:
                                break
                        restart_from, new_desc, pending_jobs, pending_jobs_stage = await self._handle_mid_pipeline_update(
                            ctx, update, all_results, stage.name,
                        )
                        self._apply_restart(ctx, restart_from, new_desc, pending_jobs, pending_jobs_stage)
                        idx = next(
                            (i for i, s in enumerate(self.stages) if s.name == restart_from),
                            -1,
                        )
                        new_stages = self.stages[idx:] if idx >= 0 else self.stages
                        sub_pipeline = ResearchPipeline(stages=new_stages)
                        return await sub_pipeline.run(ctx)
                    continue

            logger.info("=" * 60)
            logger.info("STAGE: %s", stage.name)
            logger.info("=" * 60)

            if state is not None:
                # Keep pending_jobs when resuming this stage (e.g. training/evaluation mid-poll)
                resuming_this_stage = (
                    state.current_stage == stage.name and len(state.pending_jobs) > 0
                )
                state.current_stage = stage.name
                state.current_attempt = 1
                if not resuming_this_stage:
                    state.pending_jobs = []
                state.save(ctx.workdir)

            try:
                result = await self._run_stage_with_retries(stage, ctx)
            except PipelineUpdateInterrupt as e:
                update = e.update
                while ctx.update_queue is not None:
                    try:
                        update = ctx.update_queue.get_nowait()
                    except queue.Empty:
                        break
                restart_from, new_desc, pending_jobs, pending_jobs_stage = await self._handle_mid_pipeline_update(
                    ctx, update, all_results, None,
                )
                self._apply_restart(ctx, restart_from, new_desc, pending_jobs, pending_jobs_stage)
                new_stages = self.stages
                idx = next(
                    (i for i, s in enumerate(self.stages) if s.name == restart_from),
                    -1,
                )
                new_stages = self.stages[idx:] if idx >= 0 else self.stages
                sub_pipeline = ResearchPipeline(stages=new_stages)
                return await sub_pipeline.run(ctx)

            all_results[stage.name] = result
            ctx.stage_results[stage.name] = result

            if state is not None:
                state.completed_stages[stage.name] = stage_result_to_dict(result)
                state.pending_jobs = []
                state.current_stage = None
                state.save(ctx.workdir)

            send_stage_notification(stage.name, result)

            if result.status == StageStatus.FAILED:
                logger.error(
                    "Stage '%s' failed after retries: %s",
                    stage.name, result.message,
                )
                logger.error("Pipeline aborted.")
                if state is not None:
                    state.save(ctx.workdir)
                break

            if result.status == StageStatus.SKIPPED:
                logger.info(
                    "Stage '%s' skipped: %s", stage.name, result.message,
                )
                # Check for mid-pipeline update
                update = ctx.check_for_update()
                if update is not None:
                    while ctx.update_queue is not None:
                        try:
                            update = ctx.update_queue.get_nowait()
                        except queue.Empty:
                            break
                    restart_from, new_desc, pending_jobs, pending_jobs_stage = await self._handle_mid_pipeline_update(
                        ctx, update, all_results, stage.name,
                    )
                    self._apply_restart(ctx, restart_from, new_desc, pending_jobs, pending_jobs_stage)
                    idx = next(
                        (i for i, s in enumerate(self.stages) if s.name == restart_from),
                        -1,
                    )
                    new_stages = self.stages[idx:] if idx >= 0 else self.stages
                    sub_pipeline = ResearchPipeline(stages=new_stages)
                    return await sub_pipeline.run(ctx)
                continue

            logger.info(
                "Stage '%s' completed: %s — %s",
                stage.name, result.status.value, result.message,
            )

            # Check for mid-pipeline update after successful stage
            update = ctx.check_for_update()
            if update is not None:
                while ctx.update_queue is not None:
                    try:
                        update = ctx.update_queue.get_nowait()
                    except queue.Empty:
                        break
                restart_from, new_desc, pending_jobs, pending_jobs_stage = await self._handle_mid_pipeline_update(
                    ctx, update, all_results, stage.name,
                )
                self._apply_restart(ctx, restart_from, new_desc, pending_jobs, pending_jobs_stage)
                idx = next(
                    (i for i, s in enumerate(self.stages) if s.name == restart_from),
                    -1,
                )
                new_stages = self.stages[idx:] if idx >= 0 else self.stages
                sub_pipeline = ResearchPipeline(stages=new_stages)
                return await sub_pipeline.run(ctx)

        logger.info("=" * 60)
        logger.info("PIPELINE FINISHED")
        for name, res in all_results.items():
            logger.info("  %-20s %s", name, res.status.value)
        logger.info("=" * 60)

        if state is not None:
            # Archive run summary before clearing state so reflection can access it later
            state.archive_run_summary(ctx.workdir)
            PipelineState.clear(ctx.workdir)

        return all_results

    def _apply_restart(
        self,
        ctx: PipelineContext,
        restart_from: str,
        new_desc: str,
        pending_jobs: Optional[List[str]] = None,
        pending_jobs_stage: str = "training",
    ) -> None:
        """Update context and state for restart from given stage."""
        ctx.experiment_changes = new_desc
        if ctx.agent is not None:
            ctx.agent.experiment_changes = new_desc
        state = ctx.state
        if state is not None:
            state.experiment_changes = new_desc
            stage_names_from_restart = [s.name for s in self.stages]
            try:
                idx = stage_names_from_restart.index(restart_from)
                stage_names_from_restart = stage_names_from_restart[idx:]
            except ValueError:
                pass
            for name in stage_names_from_restart:
                state.completed_stages.pop(name, None)
            state.current_stage = restart_from
            state.pending_jobs = []
            if pending_jobs and pending_jobs_stage in ("training", "evaluation"):
                state.pending_jobs = list(pending_jobs)
            state.save(ctx.workdir)
        logger.info(
            "Mid-pipeline update: restart from %s with new description (len=%d)%s",
            restart_from, len(new_desc),
            f", pending_jobs={len(pending_jobs or [])} job(s) ({pending_jobs_stage})" if pending_jobs else "",
        )

    # ------------------------------------------------------------------

    async def _run_stage_with_retries(
        self,
        stage: PipelineStage,
        ctx: PipelineContext,
    ) -> StageResult:
        """Execute a stage; on failure invoke the agent to debug and retry."""
        result = StageResult(status=StageStatus.FAILED)

        for attempt in range(1, ctx.max_retries + 1):
            if ctx.state is not None:
                ctx.state.current_attempt = attempt
                ctx.state.save(ctx.workdir)
            logger.info(
                "Stage '%s' attempt %d/%d",
                stage.name, attempt, ctx.max_retries,
            )

            try:
                result = await stage.execute(ctx)
            except PipelineUpdateInterrupt:
                # Mid-pipeline /experiment_changes: do not debug, let run() handle restart
                raise
            except TimeoutError as exc:
                result = StageResult(
                    status=StageStatus.FAILED, message=f"Timeout: {exc}",
                )
            except Exception as exc:
                logger.exception("Unexpected error in stage '%s'", stage.name)
                result = StageResult(
                    status=StageStatus.FAILED,
                    message=f"Unexpected error: {exc}",
                )

            if result.status != StageStatus.FAILED:
                return result

            debug_already_ran = bool(result.extra.get("debug_already_ran"))
            if debug_already_ran:
                logger.info(
                    "Stage '%s' already performed immediate debug in-stage; skipping pipeline-level debug",
                    stage.name,
                )

            # -- failure: invoke agent to debug ----------------------------
            if attempt >= ctx.max_retries:
                logger.error(
                    "Stage '%s' exhausted all %d retries",
                    stage.name, ctx.max_retries,
                )
                return result

            if debug_already_ran:
                logger.info("Retrying stage '%s' after in-stage debug…", stage.name)
                continue

            logger.warning(
                "Stage '%s' failed (attempt %d): %s — invoking agent to debug",
                stage.name, attempt, result.message,
            )

            # Collect logs from the first failed job (if applicable)
            debug_context_parts = [f"Stage output:\n{result.output}"]
            failed_job_name = ""
            logs = ""

            if result.failed_jobs:
                failed_info = result.failed_jobs[0]
                failed_job_name = failed_info.get("job_name", "")
                if failed_job_name:
                    try:
                        logs = ctx.job_tracker.get_logs(
                            failed_job_name,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Could not fetch logs for %s: %s",
                            failed_job_name, exc,
                        )
                        logs = f"(could not fetch logs: {exc})"

            debug_context = "\n\n".join(debug_context_parts)

            try:
                agent_response, _ = await ctx.agent.debug_failure(
                    stage_name=stage.name,
                    job_name=failed_job_name or "(unknown)",
                    logs=logs or result.output,
                    context=debug_context,
                )
                ctx.log_action(f"Agent debug response:\n{agent_response}")
            except Exception as exc:
                logger.error("Agent debug invocation failed: %s", exc)

            logger.info("Retrying stage '%s'…", stage.name)

        return result
