"""Status message formatter — builds HTML status for /status command."""

from __future__ import annotations

import json
import logging
import multiprocessing
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from mls.manager.job.utils import FINAL_JOB_STATUSES

from .base import PipelineState
from .config import get_config
from .job_tracker import JobTracker
from .telegram_notify import _escape_html

logger = logging.getLogger("pipeline")


def format_status(
    workdir: str,
    experiment_proc: Optional[multiprocessing.Process],
    experiment_model: str,
    q_procs: List[tuple[int, multiprocessing.Process, str, int, str]],
    self_procs: List[tuple[int, multiprocessing.Process, str, int, str]],
    experiment_slug: str,
    profile: str,
) -> str:
    """Build /status message as HTML: active tasks, stage progress, q state, self state, git info.

    Args:
        experiment_model: Claude model used by the experiment worker process
        q_procs: List of (req_num, process, query_text, message_id, model)
        self_procs: List of (req_num, process, query_text, message_id, model)
    """
    lines: List[str] = []
    state_for_backup = PipelineState.load(workdir)

    def _row(label: str, value: str, code_value: bool = True) -> str:
        v = _escape_html(value)
        if code_value:
            v = f"<code>{v}</code>"
        return f"<b>{label}</b> {v}"

    if experiment_proc is not None and experiment_proc.is_alive():
        state = state_for_backup
        if state is not None:
            elapsed = ""
            if state.started_at:
                try:
                    start = datetime.fromisoformat(state.started_at.replace("Z", "+00:00"))
                    delta = datetime.now(timezone.utc) - start
                    total_sec = int(delta.total_seconds())
                    h, r = divmod(total_sec, 3600)
                    m, s = divmod(r, 60)
                    elapsed = f", {h}h {m}m {s}s"
                except Exception:
                    pass
            stage_name = state.current_stage or "—"
            lines.append(
                "🔄 " + _row("Pipeline", "running", code_value=False)
                + f" · stage <code>{_escape_html(stage_name)}</code>"
                + f" · attempt {state.current_attempt}{elapsed}"
                + f" · model <code>{_escape_html(experiment_model)}</code>"
            )
            lines.append(_row("Experiment", state.experiment_slug))
            if state.experiment_changes:
                changes = state.experiment_changes.strip()
                if len(changes) > 300:
                    changes = changes[:297] + "..."
                lines.append(_row("Changes", changes, code_value=False))
            else:
                lines.append(_row("Changes", "—", code_value=False))
        else:
            lines.append("🔄 " + _row("Pipeline", "running", code_value=False))
            lines.append(_row("Experiment", experiment_slug))
    else:
        lines.append("💤 " + _row("Pipeline", "idle", code_value=False))
        lines.append(_row("Experiment", experiment_slug))

    claude = state_for_backup.claude_model if state_for_backup else "sonnet (default)"
    lines.append(_row("Claude", claude) + " (default for new processes)")

    def _iter_string_values(data: Any) -> List[str]:
        out: List[str] = []
        if isinstance(data, str):
            out.append(data)
        elif isinstance(data, dict):
            for value in data.values():
                out.extend(_iter_string_values(value))
        elif isinstance(data, list):
            for value in data:
                out.extend(_iter_string_values(value))
        return out

    def _extract_master_host_prefix(status_payload: dict[str, Any]) -> Optional[str]:
        for raw in _iter_string_values(status_payload):
            dotted = re.search(r"\.(lm-mpi-job-[a-z0-9-]+)", raw)
            if dotted:
                return dotted.group(1)
            master = re.search(r"(lm-mpi-job-[a-z0-9-]+)-mpimaster-0", raw)
            if master:
                return master.group(1)
        return None

    def _eta_from_payload(payload: dict[str, Any]) -> str:
        eta_hms = payload.get("estimated_remaining_hms")
        if isinstance(eta_hms, str) and eta_hms.strip():
            return eta_hms
        eta_seconds = payload.get("estimated_remaining_seconds")
        if isinstance(eta_seconds, (int, float)):
            total = max(0, int(eta_seconds))
            hours, rem = divmod(total, 3600)
            minutes, seconds = divmod(rem, 60)
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return "unknown"

    def _read_run_jobs_metric(prefix: str) -> Optional[dict[str, Any]]:
        cfg = get_config()
        path = cfg.run_jobs_metrics_dir / f"{prefix}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _collect_training_job_names(state: PipelineState) -> List[str]:
        names: List[str] = []
        names.extend(state.pending_jobs)
        training_stage = state.completed_stages.get("training", {})
        names.extend(training_stage.get("succeeded_jobs", []))
        for item in training_stage.get("failed_jobs", []):
            if isinstance(item, dict) and item.get("job_name"):
                names.append(str(item["job_name"]))
        for item in training_stage.get("launched_jobs", []):
            if isinstance(item, dict) and item.get("job_name"):
                names.append(str(item["job_name"]))
        seen: set[str] = set()
        unique: List[str] = []
        for name in names:
            if not name or name in seen:
                continue
            seen.add(name)
            unique.append(name)
        return unique

    if state_for_backup is not None:
        training_job_names = _collect_training_job_names(state_for_backup)
        if training_job_names:
            lines.append("")
            lines.append("")
            lines.append(f"🎯 <b>Training jobs</b> ({len(training_job_names)} tracked)")
            tracker = JobTracker(profile=profile)
            for job_name in training_job_names:
                try:
                    info = tracker.get_status(job_name)
                    raw_status = str(info.get("status", "unknown"))
                except Exception as exc:
                    lines.append(f"  · <code>{_escape_html(job_name)}</code> unknown ({_escape_html(str(exc))})")
                    continue
                j = _escape_html(job_name)
                if raw_status in FINAL_JOB_STATUSES:
                    lines.append(f"  · <code>{j}</code> done ({_escape_html(raw_status)})")
                else:
                    prefix = _extract_master_host_prefix(info)
                    eta = "unknown"
                    if prefix:
                        payload = _read_run_jobs_metric(prefix)
                        if payload is not None:
                            eta = _eta_from_payload(payload)
                    lines.append(f"  · <code>{j}</code> {_escape_html(raw_status)} · eta {_escape_html(eta)}")

    lines.append("")
    lines.append("")
    alive_q = [e for e in q_procs if e[1].is_alive()]
    if alive_q:
        lines.append("🤖 " + _row("Q handler", f"running ({len(alive_q)})", code_value=False))
        for req_num, _proc, query_text, _mid, model in alive_q:
            truncated = query_text[:80] + ("…" if len(query_text) > 80 else "")
            lines.append(f"  · #{req_num} <code>{_escape_html(truncated)}</code> · model <code>{_escape_html(model)}</code>")
    else:
        lines.append("💤 " + _row("Q handler", "idle", code_value=False))

    lines.append("")
    alive_self = [e for e in self_procs if e[1].is_alive()]
    if alive_self:
        lines.append("🛠 " + _row("Self handler", f"running ({len(alive_self)})", code_value=False))
        for req_num, _proc, query_text, _mid, model in alive_self:
            truncated = query_text[:80] + ("…" if len(query_text) > 80 else "")
            lines.append(f"  · #{req_num} <code>{_escape_html(truncated)}</code> · model <code>{_escape_html(model)}</code>")
    else:
        lines.append("💤 " + _row("Self handler", "idle", code_value=False))

    lines.append("")
    from .s3_backup import collect_running_s3_backups

    if state_for_backup is not None:
        running_backups = collect_running_s3_backups(state_for_backup)
        if running_backups:
            lines.append("☁️ " + _row("S3 backup", f"running ({len(running_backups)})", code_value=False))
            for item in running_backups:
                pid = item.get("pid", "—")
                uri = _escape_html(str(item.get("s3_uri", "—")))
                lines.append(f"  · pid <code>{pid}</code> {uri}")
        else:
            lines.append("💤 " + _row("S3 backup", "idle", code_value=False))
    else:
        lines.append("💤 " + _row("S3 backup", "idle", code_value=False))

    lines.append("")
    lines.append("")
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=workdir,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=workdir,
            text=True,
        ).strip()
        lines.append(f"📦 <b>Git</b> <code>{_escape_html(rev)}</code> (branch: <code>{_escape_html(branch)}</code>)")
    except Exception:
        lines.append("📦 " + _row("Git", "—", code_value=False))
    return "\n".join(lines)
