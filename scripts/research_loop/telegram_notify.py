"""Send pipeline stage results to Telegram via TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.

Also provides long-polling getUpdates to receive commands (e.g. /experiment_changes)
in the configured chat.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import requests

from .base import StageResult, StageStatus

logger = logging.getLogger("pipeline")

# Command to request experiment changes and rerun pipeline
CMD_EXPERIMENT_CHANGES = "/experiment_changes"

# Reaction to set on the message when /experiment_changes is received (eyes emoji)
REACTION_EYES = "👀"

# Telegram message length limit
TELEGRAM_TEXT_LIMIT = 4096


# Characters that must be escaped in Telegram MarkdownV2 (except inside code/pre blocks)
_MARKDOWNV2_ESCAPE_CHARS = set("_*[]()~`>#+-=|{}.!")

# Unicode private-use characters (U+E000–E0FF) for placeholders; not escaped by MarkdownV2
_PLACEHOLDER_BASE = 0xE000


def _escape_markdownv2_safe(text: str) -> str:
    """Escape special characters for Telegram MarkdownV2, preserving markdown entities.

    Preserves: **bold**, __underline__, `code`, [links](url), etc.
    Escapes other special chars: _*[]()~`>#+-=|{}.!
    Uses Unicode private-use chars as placeholders so they are not escaped.
    """
    # Map placeholder char (single char) -> original markdown entity
    placeholders: Dict[str, str] = {}
    placeholder_idx = 0

    def make_placeholder() -> str:
        nonlocal placeholder_idx
        ph = chr(_PLACEHOLDER_BASE + placeholder_idx)
        placeholder_idx += 1
        return ph

    protected_text = text

    # Protect inline code: `code` (do this first as it's most restrictive)
    def protect_code(m: re.Match[str]) -> str:
        ph = make_placeholder()
        placeholders[ph] = m.group(0)
        return ph

    protected_text = re.sub(r"`[^`]+`", protect_code, protected_text)

    # Protect bold: **text**
    def protect_bold(m: re.Match[str]) -> str:
        ph = make_placeholder()
        placeholders[ph] = m.group(0)
        return ph

    protected_text = re.sub(r"\*\*[^*]+\*\*", protect_bold, protected_text)

    # Protect underline: __text__
    def protect_underline(m: re.Match[str]) -> str:
        ph = make_placeholder()
        placeholders[ph] = m.group(0)
        return ph

    protected_text = re.sub(r"__[^_]+__", protect_underline, protected_text)

    # Protect links: [text](url)
    def protect_link(m: re.Match[str]) -> str:
        ph = make_placeholder()
        placeholders[ph] = m.group(0)
        return ph

    protected_text = re.sub(r"\[[^\]]+\]\([^)]+\)", protect_link, protected_text)

    # Now escape special chars in the protected text (placeholder chars are not in escape set)
    result = []
    for char in protected_text:
        if char == "\\":
            result.append("\\\\")
        elif char in _MARKDOWNV2_ESCAPE_CHARS:
            result.append("\\" + char)
        else:
            result.append(char)
    escaped = "".join(result)

    # Restore placeholders; escape only chars that break parsing inside entities (e.g. ( ) in "**text (x)**")
    # Do not escape * ` _ so that **bold** and `code` still render
    _escape_inside_entity = set("()\\.[]~>#+-=|{}!")
    # Restore in reverse insertion order so nested entities (e.g. **Ablate `x`**) get inner placeholder replaced last
    for placeholder_char, original in reversed(list(placeholders.items())):
        escaped_original = "".join(
            "\\" + c if c in _escape_inside_entity else c for c in original
        )
        escaped = escaped.replace(placeholder_char, escaped_original)

    return escaped


def _format_markdown_for_telegram(text: str) -> str:
    """Convert markdown to Telegram MarkdownV2 format.

    Rules:
    1. Tables (lines starting with |) are wrapped in code blocks
    2. Headers (# Header) are converted to ➡️ *Header* (bold with emoji prefix)
    3. Special characters are escaped for MarkdownV2 (preserving markdown entities)
    """
    lines = text.split("\n")
    result: List[str] = []
    in_table = False
    table_lines: List[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]

        # Detect table: line starts with |
        if line.strip().startswith("|"):
            if not in_table:
                # Start of table
                in_table = True
                table_lines = []
            table_lines.append(line)
            i += 1
            continue

        # End of table: current line is not a table line
        if in_table:
            # Close the table code block
            result.append("```")
            result.extend(table_lines)
            result.append("```")
            in_table = False
            table_lines = []

        # Process headers: lines starting with # (any number of #)
        header_match = re.match(r"^(#+)\s+(.+)$", line)
        if header_match:
            header_text = header_match.group(2).strip()
            # Format as ➡️ *Header* where Header is escaped (preserving its markdown)
            escaped_header = _escape_markdownv2_safe(header_text)
            result.append(f"➡️ *{escaped_header}*")
            i += 1
            continue

        # Regular line: escape special chars while preserving markdown formatting
        escaped_line = _escape_markdownv2_safe(line)
        result.append(escaped_line)
        i += 1

    # Close any open table at the end
    if in_table:
        result.append("```")
        result.extend(table_lines)
        result.append("```")

    return "\n".join(result)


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
    # Escape metadata lines for MarkdownV2
    lines = [
        _escape_markdownv2_safe(f"Stage: {stage_name}"),
        _escape_markdownv2_safe(f"Status: {result.status.value}"),
        _escape_markdownv2_safe(result.message or "(no message)"),
    ]
    body = (result.final_output or result.output or "").strip()
    if result.status == StageStatus.SUCCESS and body:
        lines.append(_escape_markdownv2_safe("Output:"))
        # Format markdown for Telegram (tables in code blocks, headers with emoji)
        formatted_body = _format_markdown_for_telegram(body)
        lines.append(formatted_body)
    text = "\n".join(lines)
    # Reserve space for "[part/total]\n" when splitting (max ~12 chars for "[999/999]\n")
    max_prefix_len = 12
    parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    result = []
    for i, part in enumerate(parts):
        if len(parts) > 1:
            # Escape prefix for MarkdownV2: [1/2] contains special chars
            prefix = _escape_markdownv2_safe(f"[{i + 1}/{len(parts)}]") + "\n"
        else:
            prefix = ""
        payload = {
            "chat_id": chat_id,
            "text": prefix + part,
            "parse_mode": "MarkdownV2",
        }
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
