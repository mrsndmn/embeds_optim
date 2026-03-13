"""Send pipeline stage results to Telegram via TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.

Also provides long-polling getUpdates to receive commands (e.g. /experiment_changes)
in the configured chat.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
from contextlib import suppress
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests

from .base import StageResult, StageStatus
from .table_md_to_png import md_table_to_png

logger = logging.getLogger("pipeline")

# Command to request experiment changes and rerun pipeline
CMD_EXPERIMENT_CHANGES = "/experiment_changes"
# Ask the agent a question about experiment report or codebase
CMD_Q = "/q"
# Ask the agent to modify its own code in scripts/research_loop
CMD_SELF = "/self"
# Show help for bot commands
CMD_HELP = "/help"
# Kill the running /experiment_changes handler and clear its state
CMD_KILL = "/kill"
# Kill the running /q handler
CMD_KILL_Q = "/kill_q"
# Kill the running /self handler
CMD_KILL_SELF = "/kill_self"
# Show status of running agents and git commit
CMD_STATUS = "/status"
# Run detached backup of artifacts to s3
CMD_S3_BACKUP = "/s3_backup"
# Kill running s3 backup processes
CMD_KILL_S3_BAKUP = "/kill_s3_bakup"
# List existing backups in s3
CMD_S3_BACKUP_LIST = "/s3_backup_list"
# Switch Claude code agent model (opus | sonnet)
CMD_MODEL = "/model"
# Restart the bot process (requires supervisor to take effect)
CMD_RESTART = "/restart"
# Set current experiment slug
CMD_EXPERIMENT = "/experiment"
# List experiment slugs
CMD_EXPERIMENT_LIST = "/experiment_list"
# Disable a pipeline stage (skip it on next run)
CMD_DISABLE_STAGE = "/disable_stage"
# Enable a previously disabled pipeline stage
CMD_ENABLE_STAGE = "/enable_stage"
# List all pipeline stages (disabled marked with (*))
CMD_LIST_STAGES = "/list_stages"
CMD_LISTE_STAGES = "/liste_stages"
# List recent MLS jobs
CMD_JOBS_LIST = "/jobs_list"
# Show available GPU instance types
CMD_GPUS = "/gpus"
# Add user to whitelist (main admin only)
CMD_WHITELIST = "/whitelist"
# Remove user from whitelist (main admin only)
CMD_UNWHITELIST = "/unwhitelist"

# Reaction to set on the message when /experiment_changes is received (eyes emoji)
REACTION_EYES = "👀"

# Telegram message length limit
TELEGRAM_TEXT_LIMIT = 4096


# Characters that must be escaped in Telegram MarkdownV2 (except inside code/pre blocks)
_MARKDOWNV2_ESCAPE_CHARS = set("_*[]()~`>#+-=|{}.!")

# Unicode private-use characters (U+E000–E0FF) for placeholders; not escaped by MarkdownV2
_PLACEHOLDER_BASE = 0xE000

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
_HTTP_PREFIXES = ("http://", "https://")
_MD_IMAGE_RE = re.compile(r"^\s*(?:[-*]\s+)?!\[(?P<caption>[^\]]*)\]\((?P<path>[^)]+)\)\s*$")
_MD_LINK_RE = re.compile(r"^\s*(?:[-*]\s+)?\[(?P<caption>[^\]]+)\]\((?P<path>[^)]+)\)\s*$")
_BARE_IMAGE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?`?(?P<path>(?:/|\.{1,2}/)?[^\s`]+?\.(?:png|jpg|jpeg|webp))`?\s*$",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class ImageReference:
    path: Path
    caption: str = ""


@dataclasses.dataclass(frozen=True)
class BodySegment:
    kind: str  # text | table | image
    content: str = ""
    image: ImageReference | None = None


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


def _to_local_image_reference(raw_path: str, caption: str = "") -> ImageReference | None:
    candidate = raw_path.strip().strip('"').strip("'")
    if not candidate:
        return None
    if candidate.startswith(_HTTP_PREFIXES):
        return None
    path = Path(candidate)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    if path.suffix.lower() not in _IMAGE_EXTENSIONS:
        return None
    if not path.is_file():
        return None
    return ImageReference(path=path, caption=caption.strip())


def _parse_image_reference_line(line: str) -> ImageReference | None:
    md_image = _MD_IMAGE_RE.match(line)
    if md_image:
        return _to_local_image_reference(md_image.group("path"), md_image.group("caption"))

    md_link = _MD_LINK_RE.match(line)
    if md_link:
        return _to_local_image_reference(md_link.group("path"), md_link.group("caption"))

    bare = _BARE_IMAGE_RE.match(line)
    if bare:
        return _to_local_image_reference(bare.group("path"))

    return None


def _split_body_into_segments(body: str) -> List[BodySegment]:
    """Split body into alternating text and table segments.

    Returns list of segments where kind is "text", "table", or "image".
    - Tables are consecutive lines that start with '|'
    - Image references are lines like:
      - ![caption](path/to/image.png)
      - [caption](path/to/image.png)
      - path/to/image.png (optionally bullet-prefixed / backticked)
    """
    lines = body.split("\n")
    segments: List[BodySegment] = []
    text_lines: List[str] = []

    def flush_text() -> None:
        if text_lines:
            segments.append(BodySegment(kind="text", content="\n".join(text_lines)))
            text_lines.clear()

    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            flush_text()
            table_lines: List[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            segments.append(BodySegment(kind="table", content="\n".join(table_lines)))
        else:
            image_ref = _parse_image_reference_line(lines[i])
            if image_ref is not None:
                flush_text()
                segments.append(BodySegment(kind="image", image=image_ref))
                i += 1
                continue
            text_lines.append(lines[i])
            i += 1
    flush_text()
    return segments


def _send_telegram_photo(
    token: str,
    chat_id: str,
    png_path: Path,
    caption: str | None = None,
    delete_after_send: bool = True,
    reply_to_message_id: int | None = None,
) -> requests.Response | None:
    """Send an image file as a photo to the chat. Returns response or None on failure."""
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    data: Dict[str, object] = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption[:1024]
    if reply_to_message_id is not None:
        data["reply_to_message_id"] = reply_to_message_id
    try:
        with open(png_path, "rb") as f:
            resp = requests.post(
                url,
                data=data,
                files={"photo": f},
                timeout=30,
            )
        if resp.status_code != 200:
            logger.warning(
                "Telegram sendPhoto returned %s: %s",
                resp.status_code,
                resp.text[:200],
            )
        return resp
    except (requests.RequestException, OSError) as exc:
        logger.warning("Failed to send Telegram photo: %s", exc)
        return None
    finally:
        if delete_after_send and png_path.exists():
            with suppress(OSError):
                png_path.unlink()


def send_stage_notification(
    stage_name: str, result: StageResult
) -> List[requests.Response]:
    """Send stage result to Telegram using TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.

    Returns list of API responses (sendMessage/sendPhoto). Empty when skipped (no token/chat).

    For training and evaluation stages: skips sending script logs when status is SUCCESS.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        logger.debug(
            "Skip Telegram notification: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set",
        )
        return []
    # Escape metadata lines for MarkdownV2
    lines = [
        _escape_markdownv2_safe(f"Stage: {stage_name}"),
        _escape_markdownv2_safe(f"Status: {result.status.value}"),
        _escape_markdownv2_safe(result.message or "(no message)"),
    ]
    body = (result.final_output or result.output or "").strip()
    all_responses: List[requests.Response] = []

    # For training and evaluation stages: don't send script logs when successful
    if result.status == StageStatus.SUCCESS and stage_name in ("training", "evaluation"):
        text = "\n".join(lines)
        parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - 12)
        all_responses.extend(_send_telegram_text_parts(token, chat_id, parts, add_part_prefix=False))
        return all_responses

    if result.status != StageStatus.SUCCESS or not body:
        text = "\n".join(lines)
        parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - 12)
        all_responses.extend(_send_telegram_text_parts(token, chat_id, parts, add_part_prefix=False))
        return all_responses

    segments = _split_body_into_segments(body)
    max_prefix_len = 12
    first_message = True

    for segment in segments:
        if segment.kind == "text":
            content = segment.content
            if not content.strip():
                continue
            formatted = _format_markdown_for_telegram(content)
            if first_message:
                text = "\n".join(lines) + "\n" + formatted
                first_message = False
            else:
                text = formatted
            parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
            all_responses.extend(
                _send_telegram_text_parts(token, chat_id, parts, add_part_prefix=len(parts) > 1)
            )
        elif segment.kind == "table":
            content = segment.content
            # table
            try:
                png_path = md_table_to_png(content, output_path=None, highlight_max=True)
                photo_resp = _send_telegram_photo(token, chat_id, png_path)
                if photo_resp is not None:
                    all_responses.append(photo_resp)
            except (RuntimeError, OSError) as exc:
                logger.warning("Table-to-PNG failed, sending as code block: %s", exc)
                formatted = _format_markdown_for_telegram(content)
                if first_message:
                    text = "\n".join(lines) + "\n" + formatted
                    first_message = False
                else:
                    text = formatted
                parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
                all_responses.extend(
                    _send_telegram_text_parts(token, chat_id, parts, add_part_prefix=len(parts) > 1)
                )
        elif segment.kind == "image":
            if segment.image is None:
                continue
            image_ref = segment.image
            caption = image_ref.caption or image_ref.path.name
            photo_resp = _send_telegram_photo(
                token=token,
                chat_id=chat_id,
                png_path=image_ref.path,
                caption=caption,
                delete_after_send=False,
            )
            if photo_resp is not None:
                all_responses.append(photo_resp)
            first_message = False

    if first_message:
        # body had only tables (or empty text segments); send header anyway
        text = "\n".join(lines)
        all_responses.extend(
            _send_telegram_text_parts(token, chat_id, [text], add_part_prefix=False)
        )

    return all_responses


def _send_telegram_text_parts(
    token: str,
    chat_id: str,
    parts: List[str],
    add_part_prefix: bool,
    reply_to_message_id: Optional[int] = None,
) -> List[requests.Response]:
    """Send text parts as Telegram messages. Optionally add [1/N] prefix and reply_to_message_id.

    Falls back to plain text (no parse_mode) if MarkdownV2 formatting fails.
    """
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    result: List[requests.Response] = []
    for i, part in enumerate(parts):
        if add_part_prefix and len(parts) > 1:
            prefix = _escape_markdownv2_safe(f"[{i + 1}/{len(parts)}]") + "\n"
            part = prefix + part
        payload: Dict[str, object] = {
            "chat_id": chat_id,
            "text": part,
            "parse_mode": "MarkdownV2",
        }
        if reply_to_message_id is not None and i == 0:
            payload["reply_to_message_id"] = reply_to_message_id
        try:
            resp = requests.post(url, json=payload, timeout=10)
            result.append(resp)
            if resp.status_code == 400 and "can't parse entities" in resp.text.lower():
                # Formatting error: retry without parse_mode
                logger.warning(
                    "Telegram MarkdownV2 parse error, retrying without formatting: %s",
                    resp.text[:200],
                )
                payload_plain = payload.copy()
                del payload_plain["parse_mode"]
                try:
                    resp_retry = requests.post(url, json=payload_plain, timeout=10)
                    result.append(resp_retry)
                    if resp_retry.status_code != 200:
                        logger.warning(
                            "Telegram plain text retry also failed %s: %s",
                            resp_retry.status_code,
                            resp_retry.text[:200],
                        )
                except requests.RequestException as exc_retry:
                    logger.warning("Failed to send Telegram plain text retry: %s", exc_retry)
            elif resp.status_code != 200:
                logger.warning(
                    "Telegram API returned %s: %s",
                    resp.status_code,
                    resp.text[:200],
                )
        except requests.RequestException as exc:
            logger.warning("Failed to send Telegram notification: %s", exc)
    return result


def send_telegram_reply(
    token: str,
    chat_id: str,
    text: str,
    reply_to_message_id: Optional[int] = None,
) -> List[requests.Response]:
    """Send a plain-text reply to the chat, optionally replying to a message.

    Splits long text into chunks. No markdown parsing (avoids escaping issues).
    """
    parts = _split_text_for_telegram(text, limit=TELEGRAM_TEXT_LIMIT)
    if not parts:
        return []
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    result: List[requests.Response] = []
    for i, part in enumerate(parts):
        payload: Dict[str, object] = {
            "chat_id": chat_id,
            "text": part,
        }
        if reply_to_message_id is not None and i == 0:
            payload["reply_to_message_id"] = reply_to_message_id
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
            logger.warning("Failed to send Telegram reply: %s", exc)
    return result


def _escape_html(text: str) -> str:
    """Escape HTML special characters for Telegram parse_mode=HTML."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def send_telegram_reply_html(
    token: str,
    chat_id: str,
    html: str,
    reply_to_message_id: Optional[int] = None,
) -> List[requests.Response]:
    """Send a reply with parse_mode=HTML. Splits at TELEGRAM_TEXT_LIMIT on newlines only.

    Falls back to plain text (no parse_mode) if HTML formatting fails.
    """
    if not html.strip():
        return []
    limit = TELEGRAM_TEXT_LIMIT
    if len(html) <= limit:
        parts = [html]
    else:
        parts = []
        rest = html
        while rest:
            if len(rest) <= limit:
                parts.append(rest)
                break
            chunk = rest[:limit]
            last_nl = chunk.rfind("\n")
            if last_nl > limit // 2:
                split_at = last_nl + 1
            else:
                split_at = limit
            parts.append(rest[:split_at])
            rest = rest[split_at:].lstrip("\n")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    result: List[requests.Response] = []
    for i, part in enumerate(parts):
        payload: Dict[str, object] = {
            "chat_id": chat_id,
            "text": part,
            "parse_mode": "HTML",
        }
        if reply_to_message_id is not None and i == 0:
            payload["reply_to_message_id"] = reply_to_message_id
        try:
            resp = requests.post(url, json=payload, timeout=10)
            result.append(resp)
            if resp.status_code == 400 and "can't parse entities" in resp.text.lower():
                # Formatting error: retry without parse_mode
                logger.warning(
                    "Telegram HTML parse error, retrying without formatting: %s",
                    resp.text[:200],
                )
                payload_plain = payload.copy()
                del payload_plain["parse_mode"]
                try:
                    resp_retry = requests.post(url, json=payload_plain, timeout=10)
                    result.append(resp_retry)
                    if resp_retry.status_code != 200:
                        logger.warning(
                            "Telegram plain text retry also failed %s: %s",
                            resp_retry.status_code,
                            resp_retry.text[:200],
                        )
                except requests.RequestException as exc_retry:
                    logger.warning("Failed to send Telegram plain text retry: %s", exc_retry)
            elif resp.status_code != 200:
                logger.warning(
                    "Telegram API returned %s: %s",
                    resp.status_code,
                    resp.text[:200],
                )
        except requests.RequestException as exc:
            logger.warning("Failed to send Telegram reply: %s", exc)
    return result


def send_telegram_reply_markdown(
    token: str,
    chat_id: str,
    body: str,
    reply_to_message_id: Optional[int] = None,
    highlight_max: bool = True,
) -> List[requests.Response]:
    """Send a markdown reply with the same logic as send_stage_notification.

    Splits body into text and table segments; tables are sent as PNG images,
    text is formatted for MarkdownV2 and split at TELEGRAM_TEXT_LIMIT.

    Args:
        token: Telegram bot token.
        chat_id: Telegram chat ID.
        body: Markdown content to send.
        reply_to_message_id: Optional message ID to reply to.
        highlight_max: If True, highlight cells with maximum values in tables.
    """
    body = (body or "").strip() or "(no response)"
    segments = _split_body_into_segments(body)
    all_responses: List[requests.Response] = []
    max_prefix_len = 12
    first_message = True

    for segment in segments:
        if segment.kind == "text":
            content = segment.content
            if not content.strip():
                continue
            formatted = _format_markdown_for_telegram(content)
            parts = _split_text_for_telegram(formatted, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
            reply_id = reply_to_message_id if first_message else None
            all_responses.extend(
                _send_telegram_text_parts(
                    token, chat_id, parts,
                    add_part_prefix=len(parts) > 1,
                    reply_to_message_id=reply_id,
                )
            )
            first_message = False
        elif segment.kind == "table":
            content = segment.content
            try:
                png_path = md_table_to_png(content, output_path=None, highlight_max=highlight_max)
                photo_resp = _send_telegram_photo(
                    token, chat_id, png_path,
                    reply_to_message_id=reply_to_message_id if first_message else None,
                )
                if photo_resp is not None:
                    all_responses.append(photo_resp)
                first_message = False
            except (RuntimeError, OSError) as exc:
                logger.warning("Table-to-PNG failed for /q reply, sending as code block: %s", exc)
                formatted = _format_markdown_for_telegram(content)
                parts = _split_text_for_telegram(formatted, limit=TELEGRAM_TEXT_LIMIT - max_prefix_len)
                reply_id = reply_to_message_id if first_message else None
                all_responses.extend(
                    _send_telegram_text_parts(
                        token, chat_id, parts,
                        add_part_prefix=len(parts) > 1,
                        reply_to_message_id=reply_id,
                    )
                )
                first_message = False
        elif segment.kind == "image":
            if segment.image is None:
                continue
            image_ref = segment.image
            caption = image_ref.caption or image_ref.path.name
            photo_resp = _send_telegram_photo(
                token=token,
                chat_id=chat_id,
                png_path=image_ref.path,
                caption=caption,
                delete_after_send=False,
                reply_to_message_id=reply_to_message_id if first_message else None,
            )
            if photo_resp is not None:
                all_responses.append(photo_resp)
            first_message = False

    if first_message:
        all_responses.extend(
            _send_telegram_text_parts(
                token, chat_id,
                [_escape_markdownv2_safe(body)],
                add_part_prefix=False,
                reply_to_message_id=reply_to_message_id,
            )
        )

    return all_responses


def get_updates(
    token: str,
    chat_id: str,
    offset: int,
    timeout_sec: int = 30,
) -> Tuple[int, List[Tuple[str, int, Optional[int]]]]:
    """Long-poll getUpdates for the given chat_id.

    Returns (next_offset, list of (text, message_id, user_id)).
    user_id is from message.from.id, or None if missing.
    """
    url = (
        f"https://api.telegram.org/bot{token}/getUpdates"
        f"?offset={offset}&timeout={timeout_sec}"
    )
    next_offset = offset
    messages: List[Tuple[str, int, Optional[int]]] = []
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
            user_id = (msg.get("from") or {}).get("id")
            messages.append((text, message_id, user_id))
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


def parse_help_command(text: str) -> bool:
    """True if text is /help or /help ..."""
    t = text.strip()
    return t == CMD_HELP or t.startswith(CMD_HELP + " ")


def parse_q_command(text: str) -> Optional[str]:
    """If text is /q <question>, return the question; else None."""
    t = text.strip()
    if not t.startswith(CMD_Q):
        return None
    rest = t[len(CMD_Q) :].strip()
    return rest


def parse_self_command(text: str) -> Optional[str]:
    """If text is /self <query>, return the query; else None."""
    t = text.strip()
    if not t.startswith(CMD_SELF):
        return None
    rest = t[len(CMD_SELF) :].strip()
    return rest


def parse_kill_command(text: str) -> bool:
    """True if text is /kill or /kill ..."""
    t = text.strip()
    return t == CMD_KILL or t.startswith(CMD_KILL + " ")


def parse_kill_q_command(text: str) -> Optional[int | str]:
    """Parse /kill_q [N]. Returns:
    - "all" if /kill_q with no number
    - int N if /kill_q N
    - None if not a /kill_q command
    """
    t = text.strip()
    if t == CMD_KILL_Q:
        return "all"
    if t.startswith(CMD_KILL_Q + " "):
        rest = t[len(CMD_KILL_Q):].strip()
        try:
            return int(rest)
        except ValueError:
            return "all"
    return None


def parse_kill_self_command(text: str) -> Optional[int | str]:
    """Parse /kill_self [N]. Returns:
    - "all" if /kill_self with no number
    - int N if /kill_self N
    - None if not a /kill_self command
    """
    t = text.strip()
    if t == CMD_KILL_SELF:
        return "all"
    if t.startswith(CMD_KILL_SELF + " "):
        rest = t[len(CMD_KILL_SELF):].strip()
        try:
            return int(rest)
        except ValueError:
            return "all"
    return None


def parse_status_command(text: str) -> bool:
    """True if text is /status or /status ..."""
    t = text.strip()
    return t == CMD_STATUS or t.startswith(CMD_STATUS + " ")


def parse_s3_backup_command(text: str) -> bool:
    """True if text is /s3_backup or /s3_backup ..."""
    t = text.strip()
    return t == CMD_S3_BACKUP or t.startswith(CMD_S3_BACKUP + " ")


def parse_kill_s3_bakup_command(text: str) -> bool:
    """True if text is /kill_s3_bakup or /kill_s3_bakup ..."""
    t = text.strip()
    return t == CMD_KILL_S3_BAKUP or t.startswith(CMD_KILL_S3_BAKUP + " ")


def parse_s3_backup_list_command(text: str) -> bool:
    """True if text is /s3_backup_list or /s3_backup_list ..."""
    t = text.strip()
    return t == CMD_S3_BACKUP_LIST or t.startswith(CMD_S3_BACKUP_LIST + " ")


def parse_model_command(text: str) -> Optional[str]:
    """If text is /model opus or /model sonnet, return 'opus' or 'sonnet'; else None."""
    t = text.strip().lower()
    if not t.startswith(CMD_MODEL):
        return None
    rest = t[len(CMD_MODEL) :].strip()
    if rest == "opus":
        return "opus"
    if rest == "sonnet":
        return "sonnet"
    return None


def parse_restart_command(text: str) -> bool:
    """True if text is /restart or /restart ..."""
    t = text.strip()
    return t == CMD_RESTART or t.startswith(CMD_RESTART + " ")


def parse_experiment_command(text: str) -> Optional[str]:
    """If text is /experiment <slug>, return the slug; else None.
    Does not match /experiment_list or /experiment_changes (requires word boundary after /experiment)."""
    t = text.strip()
    if not t.startswith(CMD_EXPERIMENT):
        return None
    rest = t[len(CMD_EXPERIMENT) :]
    # Require end of string or space after /experiment so /experiment_list and /experiment_changes don't match
    if rest.startswith("_"):
        return None
    rest = rest.strip()
    return rest if rest else None


def parse_experiment_list_command(text: str) -> bool:
    """True if text is /experiment_list or /experiment_list ..."""
    t = text.strip()
    return t == CMD_EXPERIMENT_LIST or t.startswith(CMD_EXPERIMENT_LIST + " ")


def parse_disable_stage_command(text: str) -> Optional[str]:
    """If text is /disable_stage <stage>, return the stage name; else None."""
    t = text.strip()
    if not t.startswith(CMD_DISABLE_STAGE):
        return None
    rest = t[len(CMD_DISABLE_STAGE) :].strip()
    return rest if rest else None


def parse_enable_stage_command(text: str) -> Optional[str]:
    """If text is /enable_stage <stage>, return the stage name; else None."""
    t = text.strip()
    if not t.startswith(CMD_ENABLE_STAGE):
        return None
    rest = t[len(CMD_ENABLE_STAGE) :].strip()
    return rest if rest else None


def parse_list_stages_command(text: str) -> bool:
    """True if text is /list_stages or /liste_stages (or with trailing text)."""
    t = text.strip()
    return (
        t == CMD_LIST_STAGES
        or t.startswith(CMD_LIST_STAGES + " ")
        or t == CMD_LISTE_STAGES
        or t.startswith(CMD_LISTE_STAGES + " ")
    )


def parse_jobs_list_command(text: str) -> Optional[Tuple[int, str]]:
    """Parse /jobs_list [N] [filter]. Returns (N, filter) or None if not a /jobs_list command.

    N defaults to 10 if not provided.
    filter is optional and matches as substring.

    Examples:
    - /jobs_list -> (10, "")
    - /jobs_list 20 -> (20, "")
    - /jobs_list 5 my_experiment -> (5, "my_experiment")
    - /jobs_list my_experiment -> (10, "my_experiment")
    """
    t = text.strip()
    if not (t == CMD_JOBS_LIST or t.startswith(CMD_JOBS_LIST + " ")):
        return None

    if t == CMD_JOBS_LIST:
        return (10, "")

    rest = t[len(CMD_JOBS_LIST):].strip()
    if not rest:
        return (10, "")

    parts = rest.split(None, 1)

    # Try to parse first part as number
    try:
        n = int(parts[0])
        filter_str = parts[1] if len(parts) > 1 else ""
        return (n, filter_str)
    except ValueError:
        # First part is not a number, treat entire rest as filter
        return (10, rest)


def parse_gpus_command(text: str) -> bool:
    """True if text is /gpus or /gpus ..."""
    t = text.strip()
    return t == CMD_GPUS or t.startswith(CMD_GPUS + " ")


def parse_whitelist_command(text: str) -> Optional[str]:
    """If text is /whitelist <user_id>, return the user_id; else None."""
    t = text.strip()
    if not t.startswith(CMD_WHITELIST):
        return None
    rest = t[len(CMD_WHITELIST) :].strip()
    return rest if rest else None


def parse_unwhitelist_command(text: str) -> Optional[str]:
    """If text is /unwhitelist <user_id>, return the user_id; else None."""
    t = text.strip()
    if not t.startswith(CMD_UNWHITELIST):
        return None
    rest = t[len(CMD_UNWHITELIST) :].strip()
    return rest if rest else None


def fetch_bot_username(token: str) -> Optional[str]:
    """Call Telegram getMe API once to retrieve the bot username. Returns None on failure."""
    url = f"https://api.telegram.org/bot{token}/getMe"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            logger.warning("getMe returned %s: %s", resp.status_code, resp.text[:200])
            return None
        data = resp.json()
        username = data.get("result", {}).get("username")
        if username:
            logger.info("Bot username from getMe: @%s", username)
        return username
    except (requests.RequestException, json.JSONDecodeError) as exc:
        logger.warning("getMe failed: %s", exc)
        return None


# Module-level cached bot username (set once at startup via init_bot_username)
_bot_username: Optional[str] = None


def init_bot_username(token: str) -> Optional[str]:
    """Fetch and cache the bot username. Should be called once at startup."""
    global _bot_username
    _bot_username = fetch_bot_username(token)
    return _bot_username


def get_cached_bot_username() -> Optional[str]:
    """Return the cached bot username (set by init_bot_username)."""
    return _bot_username


def strip_bot_mention(text: str) -> str:
    """Strip @bot_username suffix from Telegram commands.

    Converts e.g. ``/restart@arkhipd_bot`` → ``/restart``,
    ``/q@arkhipd_bot some question`` → ``/q some question``.

    If the bot username is not cached (init_bot_username not called) or
    the text does not contain a mention, returns text unchanged.
    """
    if _bot_username is None:
        return text
    suffix = f"@{_bot_username}"
    t = text.strip()
    # Only strip from the command part (first word)
    if " " in t:
        cmd_part, rest = t.split(" ", 1)
        if cmd_part.endswith(suffix):
            return cmd_part[: -len(suffix)] + " " + rest
    else:
        if t.endswith(suffix):
            return t[: -len(suffix)]
    return text


def get_telegram_admin_user_ids() -> Set[str]:
    """Return set of Telegram user IDs allowed to run commands (from TELEGRAM_ADMIN_USER_ID)."""
    raw = os.environ.get("TELEGRAM_ADMIN_USER_ID", "").strip()
    if not raw:
        return set()
    return {x.strip() for x in raw.split(",") if x.strip()}


HELP_MESSAGE = """\
/help — show this message
/experiment <slug> — set current experiment (for pipeline, /q, backups)
/experiment_list — list experiment slugs (experiments/*.md)
/experiment_changes <description> — request changes and rerun the pipeline (planning → … → analysis)
/q <question> — ask the agent any question (supports parallel requests)
/self <query> — ask the agent to modify its own code (admin only, supports parallel requests)
/model opus | sonnet — switch Claude code agent model (affects next pipeline and /q)
/restart — gracefully restart the bot (admin only, waits for safe state)
/whitelist <user_id> — add user to whitelist (main admin only)
/unwhitelist <user_id> — remove user from whitelist (main admin only)
/disable_stage <stage> — disable a pipeline stage (skipped on next run)
/enable_stage <stage> — re-enable a previously disabled pipeline stage
/list_stages — list all stages; disabled stages marked with (*) (alias: /liste_stages)
/jobs_list [N] [filter] — list N most recent jobs (default: 10) with optional filter
/gpus — show available GPU instance types with availability count
/kill — stop the /experiment_changes handler and clear its state
/kill_q [N] — stop /q handler (specify N when multiple are running, or omit to kill all)
/kill_self [N] — stop /self handler (specify N when multiple are running, or omit to kill all)
/status — show running agents, pipeline state, and git commit
/s3_backup — run detached backup of ./artifacts to s3
/s3_backup_list — list existing backups in s3
/kill_s3_bakup — stop running s3 backup process(es)
"""
