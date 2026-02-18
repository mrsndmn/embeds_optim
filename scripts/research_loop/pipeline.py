"""ResearchPipeline — orchestrator that runs stages with retry + agent debug."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from .base import PipelineContext, PipelineStage, StageResult, StageStatus
from .telegram_notify import send_stage_notification

logger = logging.getLogger("pipeline")


class ResearchPipeline:
    """Run a sequence of ``PipelineStage``s with agent-assisted debugging."""

    def __init__(self, stages: List[PipelineStage]):
        self.stages = stages

    async def run(self, ctx: PipelineContext) -> Dict[str, StageResult]:
        all_results: Dict[str, StageResult] = {}

        for stage in self.stages:
            logger.info("=" * 60)
            logger.info("STAGE: %s", stage.name)
            logger.info("=" * 60)

            result = await self._run_stage_with_retries(stage, ctx)
            all_results[stage.name] = result
            ctx.stage_results[stage.name] = result

            send_stage_notification(stage.name, result)

            if result.status == StageStatus.FAILED:
                logger.error(
                    "Stage '%s' failed after retries: %s",
                    stage.name, result.message,
                )
                logger.error("Pipeline aborted.")
                break

            if result.status == StageStatus.SKIPPED:
                logger.info(
                    "Stage '%s' skipped: %s", stage.name, result.message,
                )
                continue

            logger.info(
                "Stage '%s' completed: %s — %s",
                stage.name, result.status.value, result.message,
            )

        logger.info("=" * 60)
        logger.info("PIPELINE FINISHED")
        for name, res in all_results.items():
            logger.info("  %-20s %s", name, res.status.value)
        logger.info("=" * 60)

        return all_results

    # ------------------------------------------------------------------

    async def _run_stage_with_retries(
        self,
        stage: PipelineStage,
        ctx: PipelineContext,
    ) -> StageResult:
        """Execute a stage; on failure invoke the agent to debug and retry."""
        result = StageResult(status=StageStatus.FAILED)

        for attempt in range(1, ctx.max_retries + 1):
            logger.info(
                "Stage '%s' attempt %d/%d",
                stage.name, attempt, ctx.max_retries,
            )

            try:
                result = await stage.execute(ctx)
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

            # -- failure: invoke agent to debug ----------------------------
            if attempt >= ctx.max_retries:
                logger.error(
                    "Stage '%s' exhausted all %d retries",
                    stage.name, ctx.max_retries,
                )
                return result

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
