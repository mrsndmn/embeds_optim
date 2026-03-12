"""MLS platform queries — fetch job lists and GPU instance types."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

logger = logging.getLogger("pipeline")


def fetch_jobs_list(
    profile: str,
    limit: int = 10,
    filter_str: str = "",
) -> tuple[bool, str]:
    """Fetch list of recent MLS jobs and render as markdown table.

    Uses the mls ``get_list_jobs`` API to fetch all jobs (no status filter),
    then applies an optional substring filter on ``job_desc`` / ``job_name``.

    Returns (success, message_or_table).
    """
    try:
        from mls.manager.job.utils import (
            _api_call_with_retry,
            training_job_api_from_profile,
        )
    except ImportError:
        return False, "Error: mls library not available"

    try:
        _client, options = training_job_api_from_profile(profile)
        region = options["region"]

        def client_factory():
            return training_job_api_from_profile(profile)

        # Fetch more jobs to allow room for filtering; empty status tuple = all statuses
        fetch_limit = limit * 3 if filter_str else limit
        response = _api_call_with_retry(
            client_factory,
            "get_list_jobs",
            region,
            None,   # allocation_name
            (),     # status — empty tuple means all
            fetch_limit,
            0,      # offset
        )
        jobs = response.get("jobs", [])

        # Apply substring filter on job_desc and job_name
        if filter_str:
            filter_lower = filter_str.lower()
            jobs = [
                j for j in jobs
                if filter_lower in (j.get("job_desc") or "").lower()
                or filter_lower in (j.get("job_name") or "").lower()
            ]

        # Limit to requested number
        jobs = jobs[:limit]

        if not jobs:
            msg = "No jobs found"
            if filter_str:
                msg += f" matching filter '{filter_str}'"
            return True, msg

        # Build markdown table
        lines = ["| Status | Started | Duration | Description | GPUs |"]
        lines.append("|--------|---------|----------|-------------|-----:|")

        for job in jobs:
            status = job.get("status", "—")

            # Start time — prefer created_dt (ISO string from API)
            started = job.get("created_dt") or "—"
            if started != "—":
                try:
                    dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
                    started = dt.strftime("%m-%d %H:%M")
                except Exception:
                    if len(started) > 16:
                        started = started[:16]

            # Duration — API returns e.g. "6335s"; parse numeric seconds
            raw_dur = job.get("duration") or ""
            duration = "—"
            if raw_dur:
                try:
                    dur_sec = int(str(raw_dur).rstrip("s"))
                    h, rem = divmod(dur_sec, 3600)
                    m, s = divmod(rem, 60)
                    duration = f"{h}h{m:02d}m" if h > 0 else f"{m}m{s:02d}s"
                except (ValueError, TypeError):
                    duration = str(raw_dur)

            # Description (truncate to 80 chars)
            desc = job.get("job_desc") or ""
            if len(desc) > 80:
                desc = desc[:77] + "..."
            if not desc:
                desc = "—"
            # Escape pipe characters so they don't break the table
            desc = desc.replace("|", "\\|")

            # GPU count
            gpus = job.get("gpu_count", "—")
            if gpus is None:
                gpus = "—"

            lines.append(f"| {status} | {started} | {duration} | {desc} | {gpus} |")

        table = "\n".join(lines)
        return True, table

    except Exception as exc:
        logger.exception("Error fetching jobs list: %s", exc)
        return False, f"Error fetching jobs: {exc}"


def fetch_gpu_instance_types(profile: str) -> tuple[bool, str]:
    """Fetch available GPU instance types from MLS and render as markdown table.

    Filters to show only a100.* instance types.

    Returns (success, message_or_table).
    """
    try:
        from mls.manager.job.utils import training_job_api_from_profile
    except ImportError:
        return False, "Error: mls library not available"

    try:
        api, options = training_job_api_from_profile(profile)
        region = options["region"]
        response = api.instance_types(region)
        instance_types = response.get("instance_types", [])

        if not instance_types:
            return True, "No instance types available"

        # Filter to only a100.* instances
        import fnmatch
        instance_types = [
            it for it in instance_types
            if fnmatch.fnmatch(it.get("key", ""), "a100.*")
        ]

        if not instance_types:
            return True, "No a100.* instance types available"

        # Build markdown table (no sorting)
        lines = ["| Available | Instance Type | Name |"]
        lines.append("|----------:|:--------------|:-----|")

        for it in instance_types:
            count = it.get("count", 0)
            key = it.get("key", "—")
            name = it.get("name", "—")
            # Escape pipe characters in name
            name = name.replace("|", "\\|")
            # Color-code availability: ✅ if count > 0, ❌ otherwise
            avail_icon = "✅" if count > 0 else "❌"
            lines.append(f"| {avail_icon} {count} | `{key}` | {name} |")

        table = "\n".join(lines)
        return True, table

    except Exception as exc:
        logger.exception("Error fetching GPU instance types: %s", exc)
        return False, f"Error fetching GPU instance types: {exc}"
