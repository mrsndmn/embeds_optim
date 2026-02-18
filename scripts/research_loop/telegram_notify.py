"""Send pipeline stage results to Telegram via TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.

Also provides long-polling getUpdates to receive commands (e.g. /experiment_changes)
in the configured chat.
"""

from __future__ import annotations

import json
import logging
import os
from typing import List, Optional, Tuple

import requests

from .base import StageResult, StageStatus

logger = logging.getLogger("pipeline")

# Command to request experiment changes and rerun pipeline
CMD_EXPERIMENT_CHANGES = "/experiment_changes"

# Reaction to set on the message when /experiment_changes is received (eyes emoji)
REACTION_EYES = "👀"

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
    body = (result.final_output or result.output or "").strip()
    if result.status == StageStatus.SUCCESS and body:
        lines.append("Output:")
        lines.append(body)
    text = "\n".join(lines)
    # Reserve space for "[part/total]\n" when splitting (max ~12 chars for "[999/999]\n")
    max_prefix_len = 12
    parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    result = []
    for i, part in enumerate(parts):
        prefix = f"[{i + 1}/{len(parts)}]\n" if len(parts) > 1 else ""
        payload = {"chat_id": chat_id, "text": prefix + part}
        try:
            resp = requests.post(url, json=payload, timeout=10)
            result.append(resp)
            if resp.status_code != 200:
                logger.warning(
                    "Telegram API returned %s: %s",
                    resp.status_code,
                    resp.text[:200],
                )
        except requests.RequestException as exc:
            logger.warning("Failed to send Telegram notification: %s", exc)

    return result


def get_updates(
    token: str,
    chat_id: str,
    offset: int,
    timeout_sec: int = 30,
) -> Tuple[int, List[Tuple[str, int]]]:
    """Long-poll getUpdates for the given chat_id. Returns (next_offset, list of (text, message_id))."""
    url = (
        f"https://api.telegram.org/bot{token}/getUpdates"
        f"?offset={offset}&timeout={timeout_sec}"
    )
    next_offset = offset
    messages: List[Tuple[str, int]] = []
    try:
        resp = requests.get(url, timeout=timeout_sec + 10)
        if resp.status_code != 200:
            return (next_offset, [])
        data = resp.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        logger.warning("getUpdates failed: %s", exc)
        return (next_offset, [])
    for upd in data.get("result", []):
        next_offset = max(next_offset, upd.get("update_id", 0) + 1)
        msg = upd.get("message") or upd.get("edited_message")
        if not msg:
            continue
        if str(msg.get("chat", {}).get("id")) != str(chat_id):
            continue
        text = (msg.get("text") or "").strip()
        if text:
            message_id = msg.get("message_id", 0)
            messages.append((text, message_id))
    return (next_offset, messages)


def set_message_reaction(
    token: str,
    chat_id: str,
    message_id: int,
    emoji: str = REACTION_EYES,
) -> None:
    """Set a reaction (e.g. eyes emoji) on a message. Silently no-ops on failure."""
    url = f"https://api.telegram.org/bot{token}/setMessageReaction"
    payload = {
        "chat_id": chat_id,
        "message_id": message_id,
        "reaction": [{"type": "emoji", "emoji": emoji}],
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code != 200:
            logger.warning(
                "setMessageReaction returned %s: %s",
                resp.status_code,
                resp.text[:200],
            )
    except requests.RequestException as exc:
        logger.warning("setMessageReaction failed: %s", exc)


def parse_experiment_changes_command(text: str) -> Optional[str]:
    """If text is /experiment_changes <description>, return description; else None."""
    if not text.strip().startswith(CMD_EXPERIMENT_CHANGES):
        return None
    rest = text.strip()[len(CMD_EXPERIMENT_CHANGES) :].strip()
    return rest
