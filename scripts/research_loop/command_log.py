"""Telegram command logging to JSONL file with usage statistics.

Every command received via Telegram is logged to a JSONL file in the project
artifacts directory.  Each line is a JSON object with:

  - timestamp     : ISO-8601 start time (UTC)
  - command       : parsed command name (e.g. "/q", "/self", "/experiment_changes")
  - raw_text      : original message text
  - message_id    : Telegram message ID
  - user_id       : Telegram user ID
  - model         : Claude model used (if applicable)
  - duration_sec  : wall-clock seconds the command took (for agent commands)
  - tokens_input  : input token count (for agent commands)
  - tokens_output : output token count (for agent commands)
  - cost_usd      : total cost in USD (for agent commands)
  - status        : "ok" | "error"
  - error         : error message (if status == "error")
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("command_log")

COMMAND_LOG_FILENAME = "artifacts/telegram_commands.jsonl"


class CommandLog:
    """Append-only JSONL logger for Telegram commands."""

    def __init__(self, workdir: str) -> None:
        self._path = Path(workdir) / COMMAND_LOG_FILENAME
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: Dict[str, Any]) -> None:
        """Append a single JSON record to the log file."""
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.error("Failed to write command log: %s", exc)

    def log_simple_command(
        self,
        command: str,
        raw_text: str,
        message_id: int,
        user_id: int,
    ) -> None:
        """Log a lightweight / instant command (e.g. /help, /status, /kill)."""
        self._append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command,
            "raw_text": raw_text,
            "message_id": message_id,
            "user_id": user_id,
            "model": None,
            "duration_sec": None,
            "tokens_input": None,
            "tokens_output": None,
            "cost_usd": None,
            "status": "ok",
            "error": None,
        })

    def log_agent_command(
        self,
        command: str,
        raw_text: str,
        message_id: int,
        user_id: int,
        model: Optional[str] = None,
        started_at: Optional[str] = None,
        duration_sec: Optional[float] = None,
        tokens_input: Optional[int] = None,
        tokens_output: Optional[int] = None,
        cost_usd: Optional[float] = None,
        status: str = "ok",
        error: Optional[str] = None,
    ) -> None:
        """Log a command that invokes the Claude agent (e.g. /q, /self, /experiment_changes)."""
        self._append({
            "timestamp": started_at or datetime.now(timezone.utc).isoformat(),
            "command": command,
            "raw_text": raw_text,
            "message_id": message_id,
            "user_id": user_id,
            "model": model,
            "duration_sec": round(duration_sec, 2) if duration_sec is not None else None,
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "cost_usd": round(cost_usd, 6) if cost_usd is not None else None,
            "status": status,
            "error": error,
        })


class CommandTimer:
    """Context-manager helper that captures wall-clock duration."""

    def __init__(self) -> None:
        self.started_at: str = ""
        self.duration_sec: float = 0.0
        self._t0: float = 0.0

    def __enter__(self) -> "CommandTimer":
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._t0 = time.monotonic()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.duration_sec = time.monotonic() - self._t0
