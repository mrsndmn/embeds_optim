"""Send pipeline stage results to Telegram via TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import List

from .base import StageResult, StageStatus

logger = logging.getLogger("pipeline")

# Telegram message length limit
TELEGRAM_TEXT_LIMIT = 4096


def _split_text_for_telegram(text: str, limit: int = TELEGRAM_TEXT_LIMIT) -> List[str]:
    """Split text into chunks at or under limit, preferring newline boundaries."""
    if len(text) <= limit:
        return [text] if text else []
    chunks: List[str] = []
    rest = text
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        chunk = rest[:limit]
        last_nl = chunk.rfind("\n")
        if last_nl > limit // 2:
            split_at = last_nl + 1
        else:
            split_at = limit
        chunks.append(rest[:split_at])
        rest = rest[split_at:].lstrip("\n")
    return chunks


def send_stage_notification(stage_name: str, result: StageResult) -> None:
    """Send stage result to Telegram using TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        logger.debug(
            "Skip Telegram notification: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set",
        )
        return
    lines = [
        f"Stage: {stage_name}",
        f"Status: {result.status.value}",
        result.message or "(no message)",
    ]
    if result.status == StageStatus.SUCCESS and result.output:
        lines.append("Output:")
        lines.append(result.output.strip())
    text = "\n".join(lines)
    # Reserve space for "[part/total]\n" when splitting (max ~12 chars for "[999/999]\n")
    max_prefix_len = 12
    parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for i, part in enumerate(parts):
        prefix = f"[{i + 1}/{len(parts)}]\n" if len(parts) > 1 else ""
        payload = prefix + part
        data = json.dumps({"chat_id": chat_id, "text": payload}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status != 200:
                    logger.warning(
                        "Telegram API returned %s: %s",
                        resp.status,
                        resp.read().decode()[:200],
                    )
        except urllib.error.URLError as exc:
            logger.warning("Failed to send Telegram notification: %s", exc)
