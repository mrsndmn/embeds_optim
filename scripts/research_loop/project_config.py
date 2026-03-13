"""Multi-project configuration for research loop.

Supports running one research loop process that manages N projects in parallel,
where each project has its own Telegram chat, workdir, and config overrides.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .config import ResearchLoopConfig


@dataclass
class ProjectConfig:
    """Configuration for a single project managed by the research loop.

    Each project is fully self-contained with its own workdir, Telegram chat,
    and config overrides.
    """

    project_id: str
    """Unique key, e.g. "embeds_optim"."""

    workdir: str
    """Absolute path to project root."""

    telegram_bot_token: str
    """Telegram bot token (can be shared across projects)."""

    telegram_chat_id: str
    """Telegram chat ID for this project."""

    python_executable: str = field(default_factory=lambda: sys.executable)
    """Python interpreter path (default: sys.executable)."""

    config: ResearchLoopConfig = field(default_factory=ResearchLoopConfig.from_env)
    """Project-specific research loop config."""

    system_prompt_override: Optional[str] = None
    """Optional custom system prompt file path. If None, uses default template."""

    def __post_init__(self):
        """Validate required fields."""
        if not self.project_id:
            raise ValueError("project_id cannot be empty")
        if not self.workdir:
            raise ValueError("workdir cannot be empty")
        if not self.telegram_bot_token:
            raise ValueError("telegram_bot_token cannot be empty")
        if not self.telegram_chat_id:
            raise ValueError("telegram_chat_id cannot be empty")


class ProjectRegistry:
    """Registry of all projects managed by the research loop.

    Loads from a projects.yaml or projects.json file, supports env var
    interpolation in config values.
    """

    def __init__(self, projects: Dict[str, ProjectConfig]):
        self._projects = projects

    def get(self, project_id: str) -> ProjectConfig:
        """Get project config by ID. Raises KeyError if not found."""
        return self._projects[project_id]

    def get_by_chat_id(self, chat_id: str) -> Optional[ProjectConfig]:
        """Get project config by Telegram chat ID. Returns None if not found."""
        for proj in self._projects.values():
            if proj.telegram_chat_id == chat_id:
                return proj
        return None

    def list_projects(self) -> List[str]:
        """Return list of all project IDs."""
        return sorted(self._projects.keys())

    def all_configs(self) -> List[ProjectConfig]:
        """Return list of all ProjectConfig objects."""
        return list(self._projects.values())

    @classmethod
    def load(cls, path: str) -> ProjectRegistry:
        """Load project registry from YAML or JSON file.

        Supports env var interpolation in values using ${VAR_NAME} syntax.

        Expected format:

            telegram_bot_token: ${TELEGRAM_BOT_TOKEN}

            projects:
              embeds_optim:
                workdir: /path/to/workdir
                telegram_chat_id: "123456789"
                config:
                  project_slug: embeds_optim
                  mls_bin: /path/to/mls
                agent:
                  system_prompt_file: null  # or /path/to/custom_prompt.md

              another_project:
                workdir: /path/to/another
                telegram_chat_id: "987654321"
                config:
                  project_slug: another_project

        Args:
            path: Path to projects.yaml or projects.json

        Returns:
            ProjectRegistry instance

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is invalid
        """
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Projects file not found: {path}")

        # Load file
        content = path_obj.read_text(encoding="utf-8")

        # Interpolate env vars (${VAR_NAME} syntax)
        content = cls._interpolate_env_vars(content)

        # Parse YAML or JSON
        if path.endswith((".yaml", ".yml")):
            data = yaml.safe_load(content)
        elif path.endswith(".json"):
            data = json.loads(content)
        else:
            raise ValueError(f"Unsupported file format: {path} (expected .yaml, .yml, or .json)")

        if not isinstance(data, dict):
            raise ValueError(f"Invalid projects file: expected dict, got {type(data).__name__}")

        # Extract global bot token (optional, can be per-project)
        global_bot_token = data.get("telegram_bot_token", "")

        # Parse projects
        projects_data = data.get("projects", {})
        if not isinstance(projects_data, dict):
            raise ValueError("Invalid projects file: 'projects' must be a dict")

        projects: Dict[str, ProjectConfig] = {}
        for project_id, proj_data in projects_data.items():
            if not isinstance(proj_data, dict):
                raise ValueError(f"Invalid project data for '{project_id}': expected dict")

            # Extract fields
            workdir = proj_data.get("workdir")
            if not workdir:
                raise ValueError(f"Project '{project_id}' missing 'workdir'")

            chat_id = proj_data.get("telegram_chat_id")
            if not chat_id:
                raise ValueError(f"Project '{project_id}' missing 'telegram_chat_id'")

            # Bot token: use project-specific or fall back to global
            bot_token = proj_data.get("telegram_bot_token", global_bot_token)
            if not bot_token:
                raise ValueError(
                    f"Project '{project_id}' missing 'telegram_bot_token' "
                    "(set per-project or globally)"
                )

            # Python executable (optional)
            python_exe = proj_data.get("python_executable", sys.executable)

            # Config overrides
            config_overrides = proj_data.get("config", {})
            if not isinstance(config_overrides, dict):
                raise ValueError(f"Project '{project_id}' config must be a dict")

            # Build ResearchLoopConfig from overrides
            rl_config = ResearchLoopConfig.from_dict(config_overrides)

            # Agent settings
            agent_data = proj_data.get("agent", {})
            system_prompt_file = agent_data.get("system_prompt_file") if isinstance(agent_data, dict) else None

            # Create ProjectConfig
            projects[project_id] = ProjectConfig(
                project_id=project_id,
                workdir=workdir,
                telegram_bot_token=bot_token,
                telegram_chat_id=str(chat_id),
                python_executable=python_exe,
                config=rl_config,
                system_prompt_override=system_prompt_file,
            )

        if not projects:
            raise ValueError("No projects defined in projects file")

        return cls(projects)

    @staticmethod
    def _interpolate_env_vars(content: str) -> str:
        """Replace ${VAR_NAME} with environment variable values.

        Raises ValueError if a referenced variable is not set.
        """
        pattern = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')

        def replace_var(match: re.Match) -> str:
            var_name = match.group(1)
            value = os.environ.get(var_name)
            if value is None:
                raise ValueError(
                    f"Environment variable ${{{var_name}}} not set "
                    f"(referenced in projects file)"
                )
            return value

        return pattern.sub(replace_var, content)

    @classmethod
    def from_single_project(
        cls,
        project_id: str,
        workdir: str,
        telegram_bot_token: str,
        telegram_chat_id: str,
        python_executable: str,
        config: ResearchLoopConfig,
    ) -> ProjectRegistry:
        """Create a registry with a single project (for backward compatibility).

        Used when no projects.yaml exists and we fall back to env vars.
        """
        proj = ProjectConfig(
            project_id=project_id,
            workdir=workdir,
            telegram_bot_token=telegram_bot_token,
            telegram_chat_id=telegram_chat_id,
            python_executable=python_executable,
            config=config,
            system_prompt_override=None,
        )
        return cls({project_id: proj})
