"""Centralized configuration for the research loop pipeline.

All environment-specific paths and constants live here, loaded from
environment variables with sensible defaults so the code works out of the box
on the current infrastructure while being easy to override for local dev,
CI, or a different cluster.

Usage::

    from .config import get_config

    cfg = get_config()          # singleton, loaded once
    print(cfg.mls_bin)          # "/home/jovyan/.mlspace/envs/embeds_optim/bin/mls"
    print(cfg.remap_path(cwd))  # applies nfs_mount_map substitutions
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ResearchLoopConfig:
    """Immutable configuration loaded once at startup.

    Every field can be overridden via an environment variable whose name is
    ``RL_<UPPER_FIELD_NAME>``.  For example:

    - ``RL_MLS_BIN`` overrides *mls_bin*
    - ``RL_S3_PREFIX`` overrides *s3_prefix*
    - ``RL_PROJECT_SLUG`` overrides *project_slug*
    """

    # -- MLS integration -------------------------------------------------------
    mls_bin: str = "/home/jovyan/.mlspace/envs/embeds_optim/bin/mls"

    # -- S3 backup -------------------------------------------------------------
    s3_prefix: str = "s3://gigaeye-kandinsky-spark/AIRI-FusionBrain"
    """Base S3 prefix (no trailing slash). Experiment slug is appended at usage site."""

    s3cfg_path: str = "/workspace-SR004.nfs2/s3cmd/.s3cfg"

    s3_backup_log_dir: Path = Path("/workspace-SR004.nfs2/arkhip/run/s3-backup")
    """Directory for stdout/stderr logs of detached S3 backup processes."""

    # -- Run-jobs metrics (used by status_formatter) ---------------------------
    run_jobs_metrics_dir: Path = Path("/workspace-SR004.nfs2/arkhip/run-jobs")

    # -- Project identification ------------------------------------------------
    project_slug: str = "embeds_optim"
    """Identifier used in MLS job descriptions and glob patterns to filter jobs
    belonging to this project (replaces the old ``<PROJECT_SLUG>`` placeholder)."""

    # -- NFS path remapping ----------------------------------------------------
    nfs_mount_map: Dict[str, str] = field(default_factory=lambda: {
        "/mnt/virtual_ai0001053-00054_SR004-nfs2/": "/workspace-SR004.nfs2/",
    })
    """Mapping of host-visible mount prefixes to cluster-visible prefixes.
    Applied (in order) by :meth:`remap_path` so that ``os.getcwd()`` on the
    host resolves to the path the cluster expects."""

    # -- Factory ---------------------------------------------------------------

    @classmethod
    def from_env(cls) -> ResearchLoopConfig:
        """Build config from environment variables, falling back to defaults."""
        env = os.environ.get

        nfs_map_raw = env("RL_NFS_MOUNT_MAP", "")
        if nfs_map_raw:
            # Format: "src1=dst1,src2=dst2"
            nfs_mount_map: Dict[str, str] = {}
            for pair in nfs_map_raw.split(","):
                pair = pair.strip()
                if "=" not in pair:
                    continue
                src, dst = pair.split("=", 1)
                nfs_mount_map[src] = dst
        else:
            nfs_mount_map = dict(cls.__dataclass_fields__["nfs_mount_map"].default_factory())  # type: ignore[arg-type]

        s3_backup_log_dir_raw = env("RL_S3_BACKUP_LOG_DIR", "")
        run_jobs_metrics_dir_raw = env("RL_RUN_JOBS_METRICS_DIR", "")

        return cls(
            mls_bin=env("RL_MLS_BIN", cls.mls_bin),
            s3_prefix=env("RL_S3_PREFIX", cls.s3_prefix),
            s3cfg_path=env("RL_S3CFG_PATH", cls.s3cfg_path),
            s3_backup_log_dir=(
                Path(s3_backup_log_dir_raw) if s3_backup_log_dir_raw
                else cls.s3_backup_log_dir
            ),
            run_jobs_metrics_dir=(
                Path(run_jobs_metrics_dir_raw) if run_jobs_metrics_dir_raw
                else cls.run_jobs_metrics_dir
            ),
            project_slug=env("RL_PROJECT_SLUG", cls.project_slug),
            nfs_mount_map=nfs_mount_map,
        )

    @classmethod
    def from_dict(cls, overrides: Dict[str, Any]) -> ResearchLoopConfig:
        """Build config from a dict of overrides, merging with defaults.

        This is used for per-project config from YAML/JSON where each project
        can override specific fields. Unspecified fields use class defaults
        (NOT environment variables).

        Args:
            overrides: Dict of field names to values (e.g. from projects.yaml)

        Returns:
            ResearchLoopConfig with overrides applied
        """
        # Start with class defaults (not from env)
        defaults = cls(
            mls_bin=cls.mls_bin,
            s3_prefix=cls.s3_prefix,
            s3cfg_path=cls.s3cfg_path,
            s3_backup_log_dir=cls.s3_backup_log_dir,
            run_jobs_metrics_dir=cls.run_jobs_metrics_dir,
            project_slug=cls.project_slug,
            nfs_mount_map=dict(cls.__dataclass_fields__["nfs_mount_map"].default_factory()),  # type: ignore[arg-type]
        )

        # Apply overrides
        kwargs: Dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in overrides:
                value = overrides[field_name]
                # Convert path strings to Path objects where needed
                if field_name in ("s3_backup_log_dir", "run_jobs_metrics_dir"):
                    if isinstance(value, str):
                        value = Path(value)
                # Handle nfs_mount_map dict
                elif field_name == "nfs_mount_map":
                    if not isinstance(value, dict):
                        raise ValueError(f"nfs_mount_map must be a dict, got {type(value).__name__}")
                kwargs[field_name] = value
            else:
                kwargs[field_name] = getattr(defaults, field_name)

        return cls(**kwargs)

    # -- Utilities -------------------------------------------------------------

    def remap_path(self, path: str) -> str:
        """Apply *nfs_mount_map* substitutions to *path* (first match wins)."""
        for src, dst in self.nfs_mount_map.items():
            if src in path:
                path = path.replace(src, dst)
                break
        return path

    def s3_uri(self, experiment_slug: str, filename: str = "") -> str:
        """Build a full S3 URI: ``<s3_prefix>/<experiment_slug>[/<filename>]``."""
        parts = [self.s3_prefix.rstrip("/"), experiment_slug]
        if filename:
            parts.append(filename)
        return "/".join(parts)

    def job_desc_pattern(self, experiment_slug: str = "") -> str:
        """Return a glob pattern that matches training job descriptions.

        Example: ``"embeds_optim/my_exp"`` or ``"embeds_optim/"`` (all jobs).
        """
        slug = experiment_slug.strip()
        if slug:
            return f"{self.project_slug}/{slug}"
        return f"{self.project_slug}/"

    def eval_fallback_desc_pattern(self) -> str:
        """Glob pattern for finding in-progress eval jobs when script output is empty.

        Replaces the old hardcoded ``"*Eval*<PROJECT_SLUG>*"`` pattern.
        """
        return f"*Eval*{self.project_slug}*"

    def training_fallback_desc_pattern(self) -> str:
        """Glob pattern for finding in-progress training jobs (fallback).

        Replaces the old hardcoded ``"*<PROJECT_SLUG>*"`` pattern.
        """
        return f"*{self.project_slug}*"


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_config: Optional[ResearchLoopConfig] = None


def get_config() -> ResearchLoopConfig:
    """Return the module-level singleton config, creating it on first call."""
    global _config
    if _config is None:
        _config = ResearchLoopConfig.from_env()
    return _config


def set_config(cfg: ResearchLoopConfig) -> None:
    """Replace the module-level singleton (useful for tests)."""
    global _config
    _config = cfg
