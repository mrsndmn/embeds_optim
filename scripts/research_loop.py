#!/usr/bin/env python3
"""Research loop — agentic pipeline for training, evaluation, and analysis.

Orchestrates MLspace jobs (training, evaluation) with explicit polling,
and uses the Claude Agent SDK for intelligent debugging and result analysis.

Usage:
    PYTHONPATH=./src python scripts/research_loop.py [OPTIONS]

Requires:
    - claude-agent-sdk (pip install claude-agent-sdk)
    - mls Python package (job management)
    - ANTHROPIC_API_KEY environment variable
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, query


from mls.manager.job.utils import (
    FINAL_JOB_STATUSES,
    SUCCESS_JOB_STATUSES,
    _api_call_with_retry,
    filter_jobs_by_desc_glob,
    get_in_progress_jobs,
    training_job_api_from_profile,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

LOG_FMT = "%(asctime)s [%(name)-10s] %(levelname)-7s %(message)s"
LOG_DATE_FMT = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger("pipeline")


def setup_logging(verbose: bool = True) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FMT, datefmt=LOG_DATE_FMT, stream=sys.stdout)
    # Quieten noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Enums & data classes
# ---------------------------------------------------------------------------

class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageResult:
    """Outcome of a single pipeline stage execution attempt."""
    status: StageStatus
    message: str = ""
    launched_jobs: List[Dict[str, Any]] = field(default_factory=list)
    failed_jobs: List[Dict[str, Any]] = field(default_factory=list)
    succeeded_jobs: List[str] = field(default_factory=list)
    output: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# JobTracker — thin wrapper around mls API for polling
# ---------------------------------------------------------------------------

class JobTracker:
    """Manages MLS job lifecycle: status checks, polling, and log retrieval."""

    def __init__(self, profile: str = "default"):
        self.profile = profile
        self._log = logging.getLogger("job_tracker")

    # -- helpers to rebuild client on session expiry -----------------------

    def _client_factory(self):
        return training_job_api_from_profile(self.profile)

    def _region(self) -> str:
        _, opts = self._client_factory()
        return opts["region"]

    # -- single-shot operations --------------------------------------------

    def get_status(self, job_name: str) -> Dict[str, Any]:
        result = _api_call_with_retry(self._client_factory, "get_job_status", job_name)
        if not isinstance(result, dict) or "status" not in result:
            raise ValueError(f"get_job_status did not return status: {result}")
        return result

    def get_logs(self, job_name: str, tail: int = 0) -> str:
        """Fetch job logs. Returns log text."""
        region = self._region()
        result = _api_call_with_retry(
            self._client_factory, "get_job_logs", job_name, region, tail, False,
        )
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            return json.dumps(result, indent=2, ensure_ascii=False)
        return str(result)

    def get_in_progress(self, desc_pattern: str = "") -> List[Dict[str, Any]]:
        """Return currently pending/running jobs, optionally filtered by description glob."""
        jobs = get_in_progress_jobs(client_profile=self.profile)
        if desc_pattern:
            jobs = filter_jobs_by_desc_glob(jobs, desc_pattern)
        return jobs

    # -- polling loop ------------------------------------------------------

    def poll_jobs(
        self,
        job_names: List[str],
        poll_interval: int = 30,
        timeout: int = 7200,
    ) -> Dict[str, Dict[str, Any]]:
        """Block until every job in *job_names* reaches a final status.

        Returns ``{job_name: {"status": str, "success": bool}}``.
        Raises ``TimeoutError`` if *timeout* seconds elapse.
        """
        remaining = set(job_names)
        results: Dict[str, Dict[str, Any]] = {}
        start = time.monotonic()

        self._log.info("Polling %d job(s): %s", len(remaining), ", ".join(remaining))

        while remaining:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                for jn in remaining:
                    results[jn] = {"status": "timeout", "success": False}
                raise TimeoutError(
                    f"Timed out after {timeout}s waiting for jobs: {remaining}"
                )

            for job_name in list(remaining):
                try:
                    info = self.get_status(job_name)
                except Exception as exc:
                    self._log.warning("Error fetching status for %s: %s", job_name, exc)
                    continue

                status = info.get("status", "")
                self._log.debug(
                    "Job %s status=%s (elapsed %.0fs)", job_name, status, elapsed,
                )

                if status in FINAL_JOB_STATUSES:
                    success = status in SUCCESS_JOB_STATUSES
                    results[job_name] = {"status": status, "success": success}
                    remaining.discard(job_name)
                    lvl = logging.INFO if success else logging.WARNING
                    self._log.log(
                        lvl,
                        "Job %s finished: status=%s success=%s (%.0fs)",
                        job_name, status, success, elapsed,
                    )

            if remaining:
                self._log.info(
                    "Still waiting for %d job(s) — next poll in %ds (elapsed %.0fs)",
                    len(remaining), poll_interval, time.monotonic() - start,
                )
                time.sleep(poll_interval)

        return results


# ---------------------------------------------------------------------------
# AgentHelper — Claude Agent SDK wrapper
# ---------------------------------------------------------------------------

class AgentHelper:
    """Invokes the Claude agent for intelligent tasks (debugging, analysis)."""

    def __init__(self, workdir: str, python_executable: str):
        self._log = logging.getLogger("agent")
        self.workdir = workdir
        self.python_executable = python_executable

    def _build_options(self):

        return ClaudeAgentOptions(
            allowed_tools=[
                "Bash", "Read", "Write", "Edit", "Grep", "Glob",
                "mcp__mls_job__get_job_status",
                "mcp__mls_job__save_job_logs_to_file",
                "mcp__mls_job__instance_types",
            ],
            permission_mode="bypassPermissions",
            cwd=self.workdir,
            mcp_servers=[
                {
                    "name": "mls_job",
                    "command": self.python_executable,
                    "args": [
                        "-c",
                        "from mls.manager.job.mcp_server import run_mcp_server_stdio; run_mcp_server_stdio()",
                    ],
                },
            ],
        )

    async def _run_agent(self, prompt: str) -> str:
        """Run the agent with *prompt* and return concatenated text response."""

        options = self._build_options()
        self._log.info("Invoking agent…")
        self._log.debug("Agent prompt:\n%s", prompt)

        text_parts: List[str] = []
        total_cost = 0.0
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        text_parts.append(block.text)
            elif isinstance(message, ResultMessage):
                total_cost = getattr(message, "total_cost_usd", 0.0) or 0.0

        response = "\n".join(text_parts)
        self._log.info("Agent finished (cost=$%.4f). Response length: %d chars", total_cost, len(response))
        self._log.debug("Agent response:\n%s", response)
        return response

    # -- high-level methods ------------------------------------------------

    async def debug_failure(
        self,
        stage_name: str,
        job_name: str,
        logs: str,
        context: str = "",
    ) -> str:
        """Ask the agent to analyse failure logs, fix code, and commit."""
        # Truncate very long logs to keep prompt manageable
        max_log_chars = 30_000
        if len(logs) > max_log_chars:
            logs = "… (truncated) …\n" + logs[-max_log_chars:]

        prompt = f"""\
A pipeline stage **{stage_name}** failed. The failing MLS job name is `{job_name}`.

## Job logs (last portion)

```
{logs}
```

## Additional context

{context or "No additional context."}

## Your task

1. Read the logs carefully and identify the root cause of the failure.
2. If the failure is caused by a code bug in this repository, fix it.
   - The project root is `{self.workdir}`.
   - Source code is in `src/`, training scripts in `scripts/`.
   - After fixing, run `git add -A && git commit -m "fix: <short description>"`.
3. If the failure is an infrastructure/transient issue (OOM, node failure, etc.), say so
   and recommend retrying the job.
4. Print a concise summary of what you found and what you did.
"""
        return await self._run_agent(prompt)

    async def analyze_results(self, results_table: str) -> str:
        """Ask the agent to analyse evaluation results."""
        prompt = f"""\
The evaluation pipeline has finished. Here are the aggregated benchmark results:

```
{results_table}
```

## Your task

1. Analyse the table: which experiments / models perform best on each benchmark?
2. Note any anomalies (unexpectedly low scores, missing evaluations).
3. Suggest next steps (hyper-parameter changes, new experiments, further evaluation).
4. Print a concise summary with your findings and recommendations.
"""
        return await self._run_agent(prompt)

    async def custom_task(self, prompt: str) -> str:
        """Run an arbitrary agent task (for extensibility)."""
        return await self._run_agent(prompt)


# ---------------------------------------------------------------------------
# Pipeline stages — abstract base + concrete implementations
# ---------------------------------------------------------------------------

class PipelineContext:
    """Shared state threaded through all pipeline stages."""

    def __init__(
        self,
        workdir: str,
        python_executable: str,
        profile: str = "default",
        poll_interval: int = 30,
        job_timeout: int = 7200,
        max_retries: int = 3,
    ):
        self.workdir = workdir
        self.python_executable = python_executable
        self.profile = profile
        self.poll_interval = poll_interval
        self.job_timeout = job_timeout
        self.max_retries = max_retries

        self.job_tracker = JobTracker(profile=profile)
        self.agent = AgentHelper(workdir=workdir, python_executable=python_executable)

        # Accumulated history (available for agent context)
        self.stage_results: Dict[str, StageResult] = {}
        self.action_log: List[str] = []

    def log_action(self, msg: str) -> None:
        self.action_log.append(msg)
        logger.info(msg)


class PipelineStage(ABC):
    """Base class for pipeline stages."""

    name: str = "unnamed"

    @abstractmethod
    async def execute(self, ctx: PipelineContext) -> StageResult:
        """Run the stage. Return a StageResult."""
        ...

    def _run_subprocess(self, cmd: List[str], ctx: PipelineContext) -> subprocess.CompletedProcess:
        """Helper: run a subprocess with PYTHONPATH=./src in the project workdir."""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.join(ctx.workdir, "src")
        logger.info("Running: %s", " ".join(cmd))
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=ctx.workdir,
            env=env,
        )
        if result.stdout:
            logger.debug("stdout:\n%s", result.stdout)
        if result.stderr:
            logger.debug("stderr:\n%s", result.stderr)
        return result


# -- Training stage --------------------------------------------------------

class TrainingStage(PipelineStage):
    name = "training"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting training stage")

        # 1. Launch training jobs via existing script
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
        in_progress = ctx.job_tracker.get_in_progress(desc_pattern="*<PROJECT_SLUG>*")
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
                failed_jobs=[{"job_name": jn, **poll_results[jn]} for jn in failed],
                output=full_output,
            )

        ctx.log_action(f"All {len(succeeded)} training job(s) succeeded")
        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"{len(succeeded)} training job(s) completed successfully",
            succeeded_jobs=succeeded,
            output=full_output,
        )


# -- Evaluation stage ------------------------------------------------------

class EvaluationStage(PipelineStage):
    name = "evaluation"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting evaluation stage")

        # 1. Launch evaluation jobs (with --output json for machine-readable output)
        proc = self._run_subprocess(
            [ctx.python_executable, "scripts/jobs/run_evaluation.py", "--output", "json"],
            ctx,
        )

        # In json mode, stdout is the JSON, stderr has human messages
        full_output = proc.stderr + proc.stdout

        if proc.returncode != 0:
            ctx.log_action(f"run_evaluation.py exited with code {proc.returncode}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"run_evaluation.py failed (rc={proc.returncode})",
                output=full_output,
            )

        # 2. Parse launched jobs from JSON stdout
        launched_jobs: List[Dict[str, Any]] = []
        try:
            data = json.loads(proc.stdout.strip())
            launched_jobs = data.get("launched_jobs", [])
        except (json.JSONDecodeError, ValueError) as exc:
            ctx.log_action(f"Could not parse evaluation script JSON output: {exc}")

        # Extract job names from results
        job_names: List[str] = []
        for entry in launched_jobs:
            result = entry.get("result", {})
            if isinstance(result, dict) and "job_name" in result:
                job_names.append(result["job_name"])

        if not job_names:
            # Maybe jobs were already in queue — check in-progress
            in_progress = ctx.job_tracker.get_in_progress(desc_pattern="*Eval*<PROJECT_SLUG>*")
            if in_progress:
                job_names = [j["job_name"] for j in in_progress]
                ctx.log_action(
                    f"No new eval jobs launched, but found {len(job_names)} in-progress eval job(s)"
                )
            else:
                ctx.log_action("No evaluation jobs to track")
                return StageResult(
                    status=StageStatus.SUCCESS,
                    message="No evaluation jobs were launched (all benchmarks already evaluated?).",
                    output=full_output,
                    launched_jobs=launched_jobs,
                )

        ctx.log_action(f"Tracking {len(job_names)} evaluation job(s): {job_names}")

        # 3. Poll until completion
        poll_results = ctx.job_tracker.poll_jobs(
            job_names,
            poll_interval=ctx.poll_interval,
            timeout=ctx.job_timeout,
        )

        succeeded = [jn for jn, r in poll_results.items() if r["success"]]
        failed = [jn for jn, r in poll_results.items() if not r["success"]]

        if failed:
            ctx.log_action(f"Evaluation jobs failed: {failed}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"{len(failed)} evaluation job(s) failed",
                succeeded_jobs=succeeded,
                failed_jobs=[{"job_name": jn, **poll_results[jn]} for jn in failed],
                output=full_output,
                launched_jobs=launched_jobs,
            )

        ctx.log_action(f"All {len(succeeded)} evaluation job(s) succeeded")
        return StageResult(
            status=StageStatus.SUCCESS,
            message=f"{len(succeeded)} evaluation job(s) completed successfully",
            succeeded_jobs=succeeded,
            output=full_output,
            launched_jobs=launched_jobs,
        )


# -- Results stage ---------------------------------------------------------

class ResultsStage(PipelineStage):
    name = "results"

    async def execute(self, ctx: PipelineContext) -> StageResult:
        ctx.log_action("Starting results stage")

        # 1. Run results.py to collect the evaluation table
        proc = self._run_subprocess(
            [ctx.python_executable, "scripts/results.py"],
            ctx,
        )

        results_table = proc.stdout
        full_output = proc.stdout + proc.stderr

        if proc.returncode != 0:
            ctx.log_action(f"results.py exited with code {proc.returncode}")
            return StageResult(
                status=StageStatus.FAILED,
                message=f"results.py failed (rc={proc.returncode})",
                output=full_output,
            )

        if not results_table.strip():
            ctx.log_action("results.py produced no output (no checkpoints found?)")
            return StageResult(
                status=StageStatus.SUCCESS,
                message="No evaluation results found yet.",
                output=full_output,
            )

        ctx.log_action(f"Results table:\n{results_table}")

        # 2. Invoke agent to analyse results
        analysis = await ctx.agent.analyze_results(results_table)
        ctx.log_action(f"Agent analysis:\n{analysis}")

        return StageResult(
            status=StageStatus.SUCCESS,
            message="Results collected and analysed",
            output=results_table,
            extra={"analysis": analysis},
        )


# ---------------------------------------------------------------------------
# ResearchPipeline — orchestrator with retry logic
# ---------------------------------------------------------------------------

class ResearchPipeline:
    """Runs a sequence of PipelineStages with agent-assisted debugging on failure."""

    def __init__(self, stages: List[PipelineStage]):
        self.stages = stages
        self._log = logging.getLogger("pipeline")

    async def run(self, ctx: PipelineContext) -> Dict[str, StageResult]:
        all_results: Dict[str, StageResult] = {}

        for stage in self.stages:
            self._log.info("=" * 60)
            self._log.info("STAGE: %s", stage.name)
            self._log.info("=" * 60)

            result = await self._run_stage_with_retries(stage, ctx)
            all_results[stage.name] = result
            ctx.stage_results[stage.name] = result

            if result.status == StageStatus.FAILED:
                self._log.error(
                    "Stage '%s' failed after retries: %s", stage.name, result.message,
                )
                self._log.error("Pipeline aborted.")
                break

            self._log.info(
                "Stage '%s' completed: %s — %s",
                stage.name, result.status.value, result.message,
            )

        self._log.info("=" * 60)
        self._log.info("PIPELINE FINISHED")
        for name, res in all_results.items():
            self._log.info("  %-20s %s", name, res.status.value)
        self._log.info("=" * 60)

        return all_results

    async def _run_stage_with_retries(
        self, stage: PipelineStage, ctx: PipelineContext,
    ) -> StageResult:
        """Execute a stage, and on failure invoke the agent to debug + retry."""

        for attempt in range(1, ctx.max_retries + 1):
            self._log.info(
                "Stage '%s' attempt %d/%d", stage.name, attempt, ctx.max_retries,
            )

            try:
                result = await stage.execute(ctx)
            except TimeoutError as exc:
                result = StageResult(
                    status=StageStatus.FAILED,
                    message=f"Timeout: {exc}",
                )
            except Exception as exc:
                self._log.exception("Unexpected error in stage '%s'", stage.name)
                result = StageResult(
                    status=StageStatus.FAILED,
                    message=f"Unexpected error: {exc}",
                )

            if result.status != StageStatus.FAILED:
                return result

            # -- failure path: invoke agent to debug -----------------------
            if attempt >= ctx.max_retries:
                self._log.error(
                    "Stage '%s' exhausted all %d retries", stage.name, ctx.max_retries,
                )
                return result

            self._log.warning(
                "Stage '%s' failed (attempt %d): %s — invoking agent to debug",
                stage.name, attempt, result.message,
            )

            # Collect logs from the first failed job
            debug_context_parts = [f"Stage output:\n{result.output}"]
            failed_job_name = ""
            logs = ""

            if result.failed_jobs:
                failed_info = result.failed_jobs[0]
                failed_job_name = failed_info.get("job_name", "")
                if failed_job_name:
                    try:
                        logs = ctx.job_tracker.get_logs(failed_job_name, tail=500)
                    except Exception as exc:
                        self._log.warning("Could not fetch logs for %s: %s", failed_job_name, exc)
                        logs = f"(could not fetch logs: {exc})"

            debug_context = "\n\n".join(debug_context_parts)

            try:
                agent_response = await ctx.agent.debug_failure(
                    stage_name=stage.name,
                    job_name=failed_job_name or "(unknown)",
                    logs=logs or result.output,
                    context=debug_context,
                )
                ctx.log_action(f"Agent debug response:\n{agent_response}")
            except Exception as exc:
                self._log.error("Agent debug invocation failed: %s", exc)

            self._log.info("Retrying stage '%s'…", stage.name)

        return result  # should not reach here


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------

def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research loop — agentic pipeline for training, evaluation, and analysis.",
    )
    parser.add_argument(
        "--profile",
        default="default",
        help="MLS profile name (default: default).",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between job status polls (default: 30).",
    )
    parser.add_argument(
        "--job-timeout",
        type=int,
        default=86400,
        help="Max seconds to wait for a single batch of jobs (default: 72000 = 20h).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retry attempts per stage on failure (default: 3).",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip the training stage (start from evaluation).",
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skip the evaluation stage (run results only).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable DEBUG-level logging (default: True).",
    )
    return parser.parse_args()


async def async_main() -> None:
    args = build_args()
    setup_logging(verbose=args.verbose)

    workdir = os.getcwd()
    workdir = workdir.replace(
        "/mnt/virtual_ai0001053-00054_SR004-nfs2/",
        "/workspace-SR004.nfs2/",
    )
    python_executable = sys.executable

    logger.info("Research loop starting")
    logger.info("  workdir:    %s", workdir)
    logger.info("  python:     %s", python_executable)
    logger.info("  profile:    %s", args.profile)
    logger.info("  poll:       %ds", args.poll_interval)
    logger.info("  timeout:    %ds", args.job_timeout)
    logger.info("  retries:    %d", args.max_retries)

    ctx = PipelineContext(
        workdir=workdir,
        python_executable=python_executable,
        profile=args.profile,
        poll_interval=args.poll_interval,
        job_timeout=args.job_timeout,
        max_retries=args.max_retries,
    )

    # Build stage list based on flags
    stages: List[PipelineStage] = []
    if not args.skip_training:
        stages.append(TrainingStage())
    if not args.skip_evaluation:
        stages.append(EvaluationStage())
    stages.append(ResultsStage())

    pipeline = ResearchPipeline(stages=stages)
    results = await pipeline.run(ctx)

    # Exit with non-zero if any stage failed
    any_failed = any(r.status == StageStatus.FAILED for r in results.values())
    if any_failed:
        logger.error("Pipeline finished with failures")
        sys.exit(1)
    else:
        logger.info("Pipeline finished successfully")


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
