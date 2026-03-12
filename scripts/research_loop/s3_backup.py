"""S3 backup management — start, list, kill, and collect backup processes."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .base import PipelineState

logger = logging.getLogger("pipeline")


def _is_pid_alive(pid: int) -> bool:
    """Check whether process with pid exists."""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _s3cmd_path(python_executable: str) -> str:
    """Full path to s3cmd in the project Python environment."""
    return str(Path(python_executable).parent / "s3cmd")


def _backup_command(
    workdir: str,
    experiment_slug: str,
    python_executable: str,
    dt: Optional[datetime] = None,
) -> tuple[str, str]:
    now = dt or datetime.now(timezone.utc)
    date_time = now.strftime("%Y%m%d_%H%M%S")
    archive_name = f"artifacts_{date_time}.tar"
    s3_uri = f"s3://gigaeye-kandinsky-spark/AIRI-FusionBrain/{experiment_slug}/{archive_name}"
    artifacts_path = os.path.join(workdir, "artifacts")
    s3cmd = _s3cmd_path(python_executable)
    cmd = (
        f'tar -cvf - "{artifacts_path}" | '
        f"{s3cmd} --multipart-chunk-size-mb=500 --config /workspace-SR004.nfs2/s3cmd/.s3cfg "
        f'put - "{s3_uri}"'
    )
    return cmd, s3_uri


def collect_running_s3_backups(state: PipelineState) -> list[dict[str, Any]]:
    """Return backup entries whose processes are still alive."""
    running: list[dict[str, Any]] = []
    for item in state.s3_backups:
        pid_raw = item.get("pid")
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            continue
        if _is_pid_alive(pid):
            running.append(item)
    return running


def pop_finished_s3_backups(state: PipelineState) -> list[dict[str, Any]]:
    """Remove finished backup entries from state, return them."""
    running: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    for item in state.s3_backups:
        pid_raw = item.get("pid")
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            finished.append(item)
            continue
        if _is_pid_alive(pid):
            running.append(item)
        else:
            finished.append(item)
    state.s3_backups = running
    return finished


def start_s3_backup(
    workdir: str, experiment_slug: str, python_executable: str
) -> tuple[int, str, str]:
    """Launch a detached S3 backup subprocess. Returns (pid, command, s3_uri)."""
    cmd, s3_uri = _backup_command(workdir, experiment_slug, python_executable)
    log_dir = Path("/workspace-SR004.nfs2/arkhip/run/s3-backup")
    log_dir.mkdir(parents=True, exist_ok=True)
    project = Path(workdir).name
    pid = os.getpid()
    stdout_path = log_dir / f"{project}{pid}_stdout.log"
    stderr_path = log_dir / f"{project}{pid}_stderr.log"
    with open(stdout_path, "w") as fout, open(stderr_path, "w") as ferr:
        proc = subprocess.Popen(  # noqa: S603
            ["bash", "-lc", cmd],
            cwd=workdir,
            stdout=fout,
            stderr=ferr,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return proc.pid, cmd, s3_uri


def list_s3_backups(
    experiment_slug: str, python_executable: str
) -> tuple[bool, str]:
    """List existing backups in S3 for the given experiment slug.

    Returns (success, message).
    """
    s3_prefix = f"s3://gigaeye-kandinsky-spark/AIRI-FusionBrain/{experiment_slug}/"
    s3cmd = _s3cmd_path(python_executable)
    cmd = [
        s3cmd,
        "--config", "/workspace-SR004.nfs2/s3cmd/.s3cfg",
        "ls", s3_prefix,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            return False, f"s3cmd failed (code={result.returncode}): {result.stderr or result.stdout}"
        lines = [ln.strip() for ln in result.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            return True, f"No backups found at {s3_prefix}"
        # s3cmd ls output format: "2024-01-15 12:00  size  s3://bucket/path/file"
        out_lines = [f"Backups at {s3_prefix}:"]
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 4:
                size = parts[2]
                uri = parts[3]
                name = uri.rsplit("/", 1)[-1] if "/" in uri else uri
                out_lines.append(f"  {name} ({size} bytes)")
            else:
                out_lines.append(f"  {ln}")
        return True, "\n".join(out_lines)
    except subprocess.TimeoutExpired:
        return False, "s3cmd ls timed out"
    except FileNotFoundError:
        return False, "s3cmd not found"
    except Exception as exc:
        return False, f"Error listing S3: {exc}"


def kill_s3_backups(state: PipelineState) -> tuple[int, list[int]]:
    """Kill all running S3 backup processes. Returns (killed_count, still_alive_pids)."""
    killed = 0
    alive: list[int] = []
    for item in state.s3_backups:
        pid_raw = item.get("pid")
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            continue
        if not _is_pid_alive(pid):
            continue
        try:
            os.killpg(pid, signal.SIGTERM)
            killed += 1
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
                killed += 1
            except OSError:
                alive.append(pid)
    return killed, alive
