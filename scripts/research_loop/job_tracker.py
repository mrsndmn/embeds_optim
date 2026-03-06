"""JobTracker — thin wrapper around the ``mls`` API for job polling."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from mls.manager.job.utils import (
    FINAL_JOB_STATUSES,
    SUCCESS_JOB_STATUSES,
    _api_call_with_retry,
    filter_jobs_by_desc_glob,
    get_in_progress_jobs,
    training_job_api_from_profile,
)


class JobTracker:
    """Manages MLS job lifecycle: status checks, polling, and log retrieval."""

    def __init__(self, profile: str = "default"):
        self.profile = profile
        self._log = logging.getLogger("job_tracker")

    # -- helpers -----------------------------------------------------------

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
        """Fetch job logs.  Returns log text."""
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
        """Return currently pending/running jobs, optionally filtered by glob."""
        jobs = get_in_progress_jobs(client_profile=self.profile)
        if desc_pattern:
            jobs = filter_jobs_by_desc_glob(jobs, desc_pattern)
        return jobs

    # -- polling loop ------------------------------------------------------

    def poll_jobs(
        self,
        job_names: List[str],
        poll_interval: int = 30,
        timeout: int = 86400,
        check_interrupt: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Block until every job in *job_names* reaches a final status.

        Returns ``{job_name: {"status": str, "success": bool}}``.
        Raises ``TimeoutError`` if *timeout* seconds elapse.
        If *check_interrupt* is set, it is called during sleep; it may raise
        (e.g. ``PipelineUpdateInterrupt``) to abort polling.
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
                    self._log.warning(
                        "Error fetching status for %s: %s", job_name, exc,
                    )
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
                for _ in range(poll_interval):
                    time.sleep(1)
                    if check_interrupt is not None:
                        check_interrupt()

        return results
