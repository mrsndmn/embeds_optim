"""AgentHelper — Claude Agent SDK wrapper with multi-turn support.

Uses ``ClaudeSDKClient`` so a single session can hold context across
multiple follow-up queries (e.g. debug -> fix -> verify cycle).

For one-shot tasks (hypothesis generation, result analysis) the simpler
``query()`` helper is still available via ``run_oneshot``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
import uuid
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Async-safe: current session span for Langfuse (not stored on self)
_session_span_var: ContextVar[Any] = ContextVar("research_loop_session_span", default=None)

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)
from claude_agent_sdk.types import (
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
)

from .base import read_all_experiment_plans


@dataclass
class AgentStats:
    """Usage statistics from a single agent invocation."""
    tokens_input: int = 0
    tokens_output: int = 0
    cost_usd: float = 0.0

# Optional Langfuse observability (no-op when not installed or LANGFUSE_* not set)
try:
    from langfuse import get_client as _get_langfuse_client
except ImportError:
    _get_langfuse_client = None  # type: ignore[misc, assignment]


def _langfuse():
    """Return Langfuse client if available; else None. Unconfigured client no-ops."""
    if _get_langfuse_client is None:
        return None
    try:
        return _get_langfuse_client()
    except Exception as e:
        logger.error("Error getting Langfuse client: %s", e)
        return None


def _langfuse_trace_name(context: Optional[Dict[str, Any]]) -> str:
    """Human-readable trace name from Langfuse context (operation, experiment_slug)."""
    if not context:
        return "research-loop"
    op = context.get("operation") or "agent"
    slug = context.get("experiment_slug")
    if slug:
        return f"research-loop: {op} ({slug})"
    return f"research-loop: {op}"


logger = logging.getLogger("agent")

# ---------------------------------------------------------------------------
# System prompt template — injected once per session
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a research engineer assistant working on an ML experiments project.

## Project layout

- **Current working directory**: `{workdir}`
- **Source code**: `src/my/` (models, trainer, data, constants)
- **Training jobs script**: `scripts/jobs/run_training.py` — defines experiment_configs, launches MLS jobs
- **Evaluation script**: `scripts/jobs/run_evaluation.py` — launches evaluation jobs
- **Results script**: `scripts/results.py` — aggregates evaluation tables
- **Experiment plans**: `experiments/<slug>.md` — one file per experiment
- **Artifacts**: `artifacts/experiments/<experiment_name>/<model>/<checkpoint>/`

## Baseline models

Defined in `src/my/constants.py` as `BASELINE_MODELS`.

## Experiment plan format

Each experiment plan in `experiments/` follows this structure:
- **Hypothesis**: what is being tested
- **Setup**: default num_gpus, instance type, artifact paths, training function name
- **Results**: benchmark table (filled after evaluation)
- **Conclusions**: takeaway and next steps
- **Changelog**: short dated entries

IMPORTANT: `scripts/jobs/run_training.py` is the single source of truth for experiment design.
All hyperparameters, job configs, model selection, and training arguments must live there.
Do NOT duplicate this information in experiment `.md` files.

## Artifacts structure

```
artifacts/experiments/<experiment_name>/<model_name>/checkpoint-<step>/
    config.json
    model.safetensors
    evaluation/
        arc.json
        hellaswag.json
        mmlu_pro.json
```

## mls jobs cli

```
mls job logs <job_id> # retrieve job logs
mls job status <job_id> # get job status
```

## Key conventions

- All experiments must be described as code in `scripts/jobs/run_training.py` (experiment_configs list).
- Training uses `total_batch_size = per_device_train_batch_size * num_gpus * gradient_accumulation_steps`.
- Recommended per_device_train_batch_size: 1B -> 4, 3B -> 2. Recommended total_batch_size: 128.
- After code changes, always commit with a descriptive message.
- Never run `find /` or `find / ..` from root in bash; run find in the current working directory (e.g. `find .`) instead.
- For table output prefer benchmarks values to be in columns, experiments names to be in rows.
- If you generate plot/image artifacts and want them sent to Telegram, include each local image as a standalone line in one of these formats:
  - `![caption](relative/path/to/image.png)`
  - `[caption](relative/path/to/image.png)`
  - `relative/path/to/image.png`
  Keep image references outside code fences/tables so notifier can parse and upload them.

{extra_context}
"""

# System prompt for the /q command: answering user questions about experiment report or codebase
SYSTEM_PROMPT_QUESTION = """\
You are a research engineer assistant. The user will ask questions about this ML experiments project: \
experiment reports (in experiments/*.md), evaluation results, code in src/my/ and scripts/, and artifacts.

## Project layout

- **Current working directory**: `{workdir}`
- **Source code**: `src/my/` (models, trainer, data, constants)
- **Experiment plans**: `experiments/<slug>.md` — hypothesis, setup, results, conclusions
- **Training / evaluation**: `scripts/jobs/run_training.py`, `scripts/jobs/run_evaluation.py`
- **Results aggregation**: `scripts/results.py`
- **Benchmark / training progress plots**: For questions about benchmark metrics over checkpoints or TensorBoard training curves, run `scripts/benchmarks_progress.py` (evaluation JSONs) or `scripts/tensorboard_progress.py` (TensorBoard logs) to generate plots under `artifacts/plots/`; then reference the generated image paths in your answer.
- **Artifacts**: `artifacts/experiments/<experiment_name>/<model>/checkpoint-<step>/evaluation/*.json`

## Your task

Answer the user's question concisely using the project files and experiment plans. \
You may read files (Read, Grep, Glob) to gather information. Prefer short, direct answers; \
if the user asks for detail, provide it. Do not run destructive or broad bash commands (e.g. no `find /`). \
For table output prefer benchmarks values to be in columns, experiments names to be in rows.
If your answer references generated local images to upload to Telegram, put each image reference on its own line using:
`![caption](relative/path/to/image.png)` or `relative/path/to/image.png` (outside code fences/tables).

{extra_context}
"""


# Pattern: find followed by whitespace and then "/" (root) as first path argument
_FIND_FROM_ROOT_RE = re.compile(r"\bfind\s+/(\s+|$)", re.IGNORECASE)


async def _block_find_from_root_bash(
    input_data: HookInput, tool_use_id: str | None, context: HookContext
) -> HookJSONOutput:
    """PreToolUse hook: reject Bash commands that run find from filesystem root."""
    if input_data.get("tool_name") != "Bash":
        return {}
    command = input_data.get("tool_input", {}).get("command", "")
    if _FIND_FROM_ROOT_RE.search(command):
        logger.warning("Blocked bash command (find from root): %s", command[:200])
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "Running find from root (e.g. find /) is not allowed. "
                    "Use find in the current working directory (e.g. find .) instead."
                ),
            }
        }
    return {}


def _make_block_rm_outside_project(workdir: str):
    """Return a PreToolUse hook that denies Bash rm/rmdir/unlink outside project dir."""

    project_root = Path(workdir).resolve()

    def _is_path_like(token: str) -> bool:
        if not token or token.startswith("-"):
            return False
        return token.startswith("/") or token == ".." or token.startswith("../") or "/" in token

    def _resolve_path(token: str) -> Path:
        p = Path(token)
        if not p.is_absolute():
            p = (project_root / p).resolve()
        else:
            p = p.resolve()
        return p

    def _is_inside_project(path: Path) -> bool:
        try:
            path.relative_to(project_root)
            return True
        except ValueError:
            return False

    async def _hook(
        input_data: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        if input_data.get("tool_name") != "Bash":
            return {}
        command = input_data.get("tool_input", {}).get("command", "")
        raw = command.strip().lower()
        if not any(x in raw for x in ("rm ", "rmdir ", "unlink ", " -delete", "-delete ")):
            return {}
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()
        for token in tokens:
            if not _is_path_like(token):
                continue
            try:
                resolved = _resolve_path(token)
                if not _is_inside_project(resolved):
                    logger.warning(
                        "Blocked bash command (remove outside project): %s",
                        command[:200],
                    )
                    return {
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": (
                                f"Removing files outside the project directory is not allowed. "
                                f"Path {token!r} resolves outside {project_root!s}."
                            ),
                        }
                    }
            except (OSError, RuntimeError):
                continue
        return {}

    return _hook


def _build_options(
    workdir: str,
    python_executable: str,
    system_prompt: str,
    model: str = "sonnet",
) -> ClaudeAgentOptions:
    """Build agent options shared by both one-shot and multi-turn modes."""
    return ClaudeAgentOptions(
        system_prompt=system_prompt,
        model=model,
        allowed_tools=[
            "Bash", "Read", "Write", "Edit", "Grep", "Glob",
            # "mcp__mls_job__get_job_status",
            # "mcp__mls_job__save_job_logs_to_file",
            # "mcp__mls_job__instance_types",
        ],
        permission_mode="bypassPermissions",
        cwd=workdir,
        hooks={
            "PreToolUse": [
                HookMatcher(
                    matcher="Bash",
                    hooks=[
                        _block_find_from_root_bash,
                        _make_block_rm_outside_project(workdir),
                    ],
                ),
            ],
        },
        # mcp_servers={
        #     "mls_job": {
        #         "command": python_executable,
        #         "args": [
        #             "-c",
        #             (
        #                 "from mls.manager.job.mcp_server import run_mcp_server_stdio; "
        #                 "run_mcp_server_stdio()"
        #             ),
        #         ],
        #     },
        # },
    )


def _collect_text(message: Any) -> str:
    """Extract text blocks from an AssistantMessage; include tool calls without outputs.

    Tool arguments are included for all tools except Write (to avoid large content).
    """
    parts: List[str] = []
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                parts.append(block.text)
            elif isinstance(block, ToolUseBlock):
                name = getattr(block, "name", "?")
                inp = getattr(block, "input", None) or {}
                if name == "Write" or not inp:
                    parts.append(f"[Tool: {name}]")
                else:
                    args_str = repr(inp)
                    if len(args_str) > 100:
                        args_str = args_str[:97] + "..."
                    parts.append(f"[Tool: {name}] {args_str}")
    return "\n".join(parts)


def _format_block(block: Any) -> str:
    """Format a single content block for display/logging (text, tool use, tool result)."""
    if isinstance(block, str):
        return block
    if isinstance(block, TextBlock):
        return block.text
    if isinstance(block, ToolUseBlock):
        inp = getattr(block, "input", None) or {}
        return f"[tool_use {getattr(block, 'name', '?')}] {inp!r}"
    if isinstance(block, ToolResultBlock):
        tid = getattr(block, "tool_use_id", "?")
        err = getattr(block, "is_error", None)
        content = getattr(block, "content", None)
        if err:
            return f"[tool_result {tid}] error=True content={content!r}"
        return f"[tool_result {tid}] {content!r}"
    return f"[block {type(block).__name__}]"


def _serialize_block_for_langfuse(block: Any, max_chars: int = 2000) -> Dict[str, Any]:
    """Serialize a single block for Langfuse (type + content preview)."""
    if isinstance(block, str):
        return {"type": "text", "content": block[:max_chars]}
    if isinstance(block, TextBlock):
        return {"type": "text", "content": (block.text or "")[:max_chars]}
    if isinstance(block, ToolUseBlock):
        inp = getattr(block, "input", None) or {}
        return {
            "type": "tool_use",
            "name": getattr(block, "name", "?"),
            "id": getattr(block, "id", None),
            "input": inp,
        }
    if isinstance(block, ToolResultBlock):
        content = getattr(block, "content", None)
        if isinstance(content, str) and len(content) > max_chars:
            content = content[:max_chars] + "..."
        return {
            "type": "tool_result",
            "tool_use_id": getattr(block, "tool_use_id", "?"),
            "is_error": getattr(block, "is_error", None),
            "content": content,
        }
    return {"type": type(block).__name__}


def _message_to_langfuse_payload(msg: Any) -> Dict[str, Any]:
    """Serialize a message to a dict for Langfuse (role + type + blocks)."""
    if isinstance(msg, UserMessage):
        content = msg.content
        raw = [content] if isinstance(content, str) else content
        blocks = [_serialize_block_for_langfuse(b) for b in raw]
        return {"role": "user", "message_type": "UserMessage", "blocks": blocks}
    if isinstance(msg, AssistantMessage):
        blocks = [_serialize_block_for_langfuse(b) for b in msg.content]
        return {"role": "assistant", "message_type": "AssistantMessage", "blocks": blocks}
    if isinstance(msg, ResultMessage):
        return {
            "role": "result",
            "message_type": "ResultMessage",
            "total_cost_usd": getattr(msg, "total_cost_usd", None),
        }
    return {"message_type": type(msg).__name__}


def _usage_from_result_message(msg: Any) -> Optional[Dict[str, int]]:
    """Extract token usage from ResultMessage for Langfuse and logging.

    Returns dict with 'input' and 'output' keys (token counts), or None if unavailable.
    """
    if not isinstance(msg, ResultMessage):
        return None
    raw = getattr(msg, "usage", None)
    if raw is None:
        return None
    if isinstance(raw, dict):
        inp = raw.get("input_tokens") or raw.get("input")
        out = raw.get("output_tokens") or raw.get("output")
    else:
        inp = getattr(raw, "input_tokens", None) or getattr(raw, "input", None)
        out = getattr(raw, "output_tokens", None) or getattr(raw, "output", None)
    if inp is None and out is None:
        return None
    return {"input": int(inp) if inp is not None else 0, "output": int(out) if out is not None else 0}


def _format_usage_log(usage: Optional[Dict[str, int]]) -> str:
    """Format usage dict for log output."""
    if not usage:
        return "tokens=n/a"
    parts = []
    if usage.get("input") is not None:
        parts.append(f"in={usage['input']}")
    if usage.get("output") is not None:
        parts.append(f"out={usage['output']}")
    if parts:
        return "tokens(" + ", ".join(parts) + ")"
    return "tokens=n/a"


def _iter_blocks(messages: List[Any]):
    """Yield (message, block) for every block in messages (for tool span pairing)."""
    for msg in messages:
        if isinstance(msg, UserMessage):
            content = msg.content
            raw = [content] if isinstance(content, str) else content
            for block in raw:
                yield msg, block
        elif isinstance(msg, AssistantMessage):
            for block in msg.content:
                yield msg, block


# ---------------------------------------------------------------------------
# AgentHelper
# ---------------------------------------------------------------------------

class AgentHelper:
    """Invokes Claude for intelligent research-loop tasks.

    Supports both:
    * **one-shot** calls (``run_oneshot``) — independent ``query()`` calls
    * **multi-turn sessions** (``open_session`` / ``send`` / ``close_session``) —
      via ``ClaudeSDKClient`` for iterative debug / review / coding flows
    """

    def __init__(
        self,
        workdir: str,
        python_executable: str,
        experiment_changes: str = "",
        model: str = "sonnet",
        system_prompt_override: Optional[str] = None,
    ):
        self._log = logging.getLogger("agent")
        self.workdir = workdir
        self.python_executable = python_executable
        self.experiment_changes = experiment_changes
        self._model = model
        self._system_prompt_override = system_prompt_override
        self._active_client: Optional[ClaudeSDKClient] = None
        self._session_turn_count = 0  # for Langfuse per-message spans
        self.last_stats: AgentStats = AgentStats()  # populated after each run_oneshot call

    # -- system prompt construction ----------------------------------------

    def _system_prompt(self, extra_context: str = "") -> str:
        """Build system prompt, using custom override file if specified.

        If system_prompt_override is set (path to a file), load and use that.
        Otherwise use the default SYSTEM_PROMPT template.
        """
        if self._system_prompt_override:
            try:
                prompt_template = Path(self._system_prompt_override).read_text(encoding="utf-8")
                return prompt_template.format(extra_context=extra_context, workdir=self.workdir)
            except Exception as e:
                self._log.warning(
                    "Failed to load custom system prompt from %s: %s. Using default.",
                    self._system_prompt_override,
                    e,
                )
        return SYSTEM_PROMPT.format(extra_context=extra_context, workdir=self.workdir)

    def _experiment_context(self) -> str:
        """Build extra-context block: user-requested changes (highest priority), then experiment plans."""
        parts: List[str] = []
        if self.experiment_changes.strip():
            parts.append(
                "## User-requested experiment changes (HIGHEST PRIORITY)\n\n"
                "These override experiment conclusions and observations in experiment files. "
                "Follow these instructions first.\n\n"
                f"{self.experiment_changes.strip()}\n"
            )
        plans = read_all_experiment_plans(self.workdir)
        parts.append(f"## Current experiment plans\n\n{plans}")
        return "\n".join(parts)

    def _question_system_prompt(self) -> str:
        """System prompt for answering user questions about experiment report or codebase (/q command)."""
        extra = self._experiment_context()
        return SYSTEM_PROMPT_QUESTION.format(workdir=self.workdir, extra_context=extra)

    # -- one-shot ----------------------------------------------------------

    async def run_oneshot(
        self,
        prompt: str,
        extra_context: str = "",
        langfuse_context: Optional[Dict[str, Any]] = None,
        system_prompt_override: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Run a single agent task and return (full_response, last_assistant_text).

        full_response: concatenation of all AssistantMessage text parts (verbose).
        last_assistant_text: text from the last AssistantMessage only (summary).
        """
        if system_prompt_override is not None:
            system_prompt = system_prompt_override
        else:
            full_context = self._experiment_context()
            if extra_context:
                full_context += f"\n\n{extra_context}"
            system_prompt = self._system_prompt(full_context)

        options = _build_options(
            self.workdir, self.python_executable,
            system_prompt,
            model=self._model,
        )
        self._log.info("Invoking one-shot agent…")
        self._log.debug("Prompt:\n%s", prompt[:500])

        lf = _langfuse()
        lf_meta = langfuse_context or {}
        agent_name = lf_meta.get("operation", "oneshot")
        span_ctx = (
            lf.start_as_current_observation(
                as_type="agent",
                name=f"research-loop/{agent_name}",
                input=prompt,
                metadata=lf_meta,
            )
            if lf else nullcontext()
        )
        gen_ctx = (
            lf.start_as_current_observation(
                as_type="generation",
                name="claude-query",
                model=self._model,
                input=prompt,
            )
            if lf else nullcontext()
        )
        text_parts: List[str] = []
        last_assistant_text = ""
        oneshot_messages: List[Any] = []
        total_cost = 0.0
        usage_details: Optional[Dict[str, int]] = None
        with span_ctx as root_span:
            if root_span is not None and lf_meta:
                try:
                    root_span.update_trace(
                        name=_langfuse_trace_name(langfuse_context),
                        metadata=lf_meta,
                    )
                except Exception as e:
                    self._log.error("Error updating root span trace: %s", e)
                    pass
            with gen_ctx as gen:
                async for message in query(prompt=prompt, options=options):
                    self._display_message(message)
                    oneshot_messages.append(message)
                    if isinstance(message, AssistantMessage):
                        t = _collect_text(message)
                        text_parts.append(t)
                        last_assistant_text = t
                    elif isinstance(message, ResultMessage):
                        total_cost = getattr(message, "total_cost_usd", 0.0) or 0.0
                        usage_details = _usage_from_result_message(message)
                response = "\n".join(text_parts)
                if gen is not None:
                    gen.update(
                        output=response,
                        cost_details={"total_cost": total_cost},
                        usage_details=usage_details,
                    )
            if root_span is not None and oneshot_messages:
                try:
                    # Tool spans: start on ToolUseBlock, end on ToolResultBlock
                    pending_tools: Dict[str, Any] = {}
                    for _msg, block in _iter_blocks(oneshot_messages):
                        if isinstance(block, ToolUseBlock):
                            tool_name = getattr(block, "name", "tool")
                            tool_id = getattr(block, "id", None)
                            tool_inp = getattr(block, "input", None) or {}
                            obs = root_span.start_observation(
                                name=tool_name,
                                as_type="tool",
                                input=tool_inp,
                                metadata={"tool_use_id": tool_id},
                            )
                            if tool_id is not None:
                                pending_tools[tool_id] = obs
                        elif isinstance(block, ToolResultBlock):
                            tid = getattr(block, "tool_use_id", None)
                            obs = pending_tools.pop(tid, None) if tid else None
                            if obs is not None:
                                content = getattr(block, "content", None)
                                obs.update(output=content)
                                obs.end()
                    for obs in pending_tools.values():
                        obs.end()
                    # Message spans (span = unit of work)
                    for idx, msg in enumerate(oneshot_messages):
                        payload = _message_to_langfuse_payload(msg)
                        msg_span = root_span.start_observation(
                            name=f"message-{idx}-{payload.get('message_type', 'msg')}",
                            as_type="span",
                            input=payload,
                            metadata={"message_index": idx},
                        )
                        msg_span.end()
                    root_span.update(
                        metadata={
                            "message_count": len(oneshot_messages),
                            "messages": [_message_to_langfuse_payload(m) for m in oneshot_messages],
                        },
                    )
                except Exception as e:
                    self._log.error("Error adding oneshot messages to Langfuse: %s", e)

        if lf is not None:
            try:
                lf.flush()
            except Exception as e:
                self._log.error("Error flushing Langfuse: %s", e)

        self.last_stats = AgentStats(
            tokens_input=(usage_details or {}).get("input", 0) or 0,
            tokens_output=(usage_details or {}).get("output", 0) or 0,
            cost_usd=total_cost,
        )
        self._log.info(
            "One-shot agent done (cost=$%.4f, %s, %d chars)",
            total_cost,
            _format_usage_log(usage_details),
            len(response),
        )
        final_output = last_assistant_text or response
        return (response, final_output)

    async def answer_question(
        self,
        question: str,
        langfuse_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """Answer a user question about the experiment report or codebase (used by Telegram /q command).

        Uses SYSTEM_PROMPT_QUESTION so the agent focuses on reading files and giving concise answers.
        Returns (full_response, last_assistant_text).
        """
        return await self.run_oneshot(
            question,
            system_prompt_override=self._question_system_prompt(),
            langfuse_context=langfuse_context or {"operation": "telegram_q"},
        )

    async def self_modify_code(
        self,
        query: str,
        langfuse_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """Modify the research loop code itself (used by Telegram /self command).

        Uses a specialized system prompt that allows code modifications in scripts/research_loop/.
        Commits changes at the end.
        Returns (full_response, last_assistant_text).
        """
        system_prompt = f"""\
You are Claude Code running as an autonomous agent that can modify its own codebase.

## Project layout

- **Current working directory**: `{self.workdir}`
- **Research loop code**: `scripts/research_loop/` — YOUR OWN CODE that you can modify
- **Main entry**: `scripts/research_loop/__main__.py`
- **Agent wrapper**: `scripts/research_loop/agent.py`
- **Pipeline**: `scripts/research_loop/pipeline.py`
- **Stages**: `scripts/research_loop/stages/` (hypothesis.py, planning.py, coding.py, testing.py, review.py, training.py, evaluation.py, results.py, analysis.py, reflection.py)
- **Telegram integration**: `scripts/research_loop/telegram_notify.py`
- **Base classes**: `scripts/research_loop/base.py`

## Your task

The user will ask you to modify your own code in `scripts/research_loop/`. You should:

1. Read the relevant files to understand the current implementation
2. Make the requested changes using Edit or Write tools
3. Test your changes if possible (run dry-run or syntax checks)
4. Commit the changes with a clear commit message:
   ```bash
   git add scripts/research_loop/ && git commit -m "feat: <description of changes>"
   ```
5. Print a concise summary of what you changed and why

## Important notes

- Focus ONLY on code in `scripts/research_loop/` (your own code)
- Do NOT modify experiment code, training code, or other parts of the project
- Always commit your changes at the end
- Be careful not to break existing functionality
- Test your changes when possible

## User query

{query}
"""
        return await self.run_oneshot(
            query,
            system_prompt_override=system_prompt,
            langfuse_context=langfuse_context or {"operation": "telegram_self"},
        )

    # -- multi-turn session ------------------------------------------------

    async def open_session(
        self,
        initial_prompt: str,
        extra_context: str = "",
        langfuse_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str]:
        """Start a ``ClaudeSDKClient`` session and send the first prompt.

        Returns (response, final_output): full response text and last agent message only.
        """
        full_context = self._experiment_context()
        if extra_context:
            full_context += f"\n\n{extra_context}"

        options = _build_options(
            self.workdir, self.python_executable,
            self._system_prompt(full_context),
            model=self._model,
        )
        self._log.info("Opening multi-turn session…")
        lf = _langfuse()
        lf_meta = langfuse_context or {}
        self._session_turn_count = 0
        session_span = None
        if lf:
            agent_name = lf_meta.get("operation", "session")
            session_span = lf.start_observation(
                name=f"research-loop/{agent_name}",
                as_type="agent",
                input=initial_prompt[:2000],
                metadata=lf_meta,
            )
            if lf_meta:
                try:
                    session_span.update_trace(
                        name=_langfuse_trace_name(langfuse_context),
                        metadata=lf_meta,
                    )
                except Exception as e:
                    self._log.error("Error updating session span trace: %s", e)
            _session_span_var.set(session_span)
        client = ClaudeSDKClient(options=options)
        await client.connect()
        self._active_client = client
        # Send the initial prompt as a user query so the agent responds
        await client.query(initial_prompt)
        return await self._drain_response(session_span, initial_prompt)

    async def send(self, prompt: str) -> Tuple[str, str]:
        """Send a follow-up message in the current session. Returns (response, final_output)."""
        if self._active_client is None:
            raise RuntimeError("No active session — call open_session first")
        session_span = _session_span_var.get()

        self._log.info("Sending follow-up to agent…")
        self._log.debug("Follow-up prompt:\n%s", prompt[:500])
        await self._active_client.query(prompt)
        return await self._drain_response(session_span, prompt)

    async def close_session(self) -> None:
        """Disconnect the current multi-turn session."""
        session_span = _session_span_var.get()
        if session_span is not None:
            try:
                session_span.end()
            except Exception as e:
                self._log.error("Error ending session span: %s", e)
            _session_span_var.set(None)
        if self._active_client is not None:
            self._log.info("Closing agent session")
            await self._active_client.disconnect()
            self._active_client = None

    def _message_blocks(self, msg: Any) -> List[tuple]:
        """Return list of (label, formatted_block) for every block in the message."""
        blocks: List[tuple] = []
        if isinstance(msg, UserMessage):
            content = msg.content
            raw = [content] if isinstance(content, str) else content
            for block in raw:
                blocks.append(("User", _format_block(block)))
        elif isinstance(msg, AssistantMessage):
            for block in msg.content:
                blocks.append(("Claude", _format_block(block)))
        return blocks

    def _display_message(self, msg: Any) -> Any:
        """Display and log all message content: text, tool calls, tool results."""
        if isinstance(msg, SystemMessage):
            return msg
        if isinstance(msg, ResultMessage):
            cost = getattr(msg, "total_cost_usd", None)
            print("Result ended" + (f" (cost=${cost:.4f})" if cost is not None else ""))
            return msg
        blocks = self._message_blocks(msg)
        for label, formatted in blocks:
            print(f"{label}: {formatted}")
            self._log.debug("%s: %s", label, formatted)
        return msg

    async def _drain_response(
        self,
        session_span: Any,
        prompt: str,
        timeout_seconds: float = 1800.0,
        first_message_timeout_seconds: float = 300.0,
    ) -> Tuple[str, str]:
        """Read all messages from the current session until a ResultMessage.

        Returns (response, final_output) where response is the full concatenated
        agent text and final_output is the last AssistantMessage text only.
        session_span: Langfuse session observation (or None); passed explicitly,
            not stored on self. Its output is updated with the response.
        prompt: The user prompt for this turn (for the generation child).
        If the stream never yields any message, raises asyncio.TimeoutError after
        first_message_timeout_seconds (default 2 min). Once at least one message
        is received, the full timeout_seconds (default 30 min) applies to the
        entire drain.
        """
        assert self._active_client is not None
        text_parts: List[str] = []
        all_messages: List[Any] = []
        total_cost = 0.0
        usage_details: Optional[Dict[str, int]] = None
        first_message_seen = False
        last_assistant_text = ""

        message_index = 0

        async def _collect() -> Tuple[str, str]:
            nonlocal total_cost, usage_details, first_message_seen, message_index, last_assistant_text
            self._log.info(
                "Draining response… (first message timeout=%.0fs, total=%.0fs)",
                first_message_timeout_seconds, timeout_seconds,
            )
            stream = self._active_client.receive_response()
            while True:
                try:
                    if not first_message_seen:
                        try:
                            message = await asyncio.wait_for(
                                stream.__anext__(),
                                timeout=first_message_timeout_seconds,
                            )
                        except asyncio.TimeoutError:
                            self._log.error(
                                "No message from agent stream within %.0fs; "
                                "API may be stuck or unreachable.",
                                first_message_timeout_seconds,
                            )
                            raise
                        first_message_seen = True
                        self._log.info("First message received: %s", type(message).__name__)
                    else:
                        message = await stream.__anext__()
                except StopAsyncIteration:
                    break
                message_index += 1
                all_messages.append(message)
                blocks = self._message_blocks(message)
                self._log.info(
                    "Message %d: %s (%d block(s))",
                    message_index,
                    type(message).__name__,
                    len(blocks),
                )
                self._display_message(message)
                if isinstance(message, AssistantMessage):
                    t = _collect_text(message)
                    text_parts.append(t)
                    last_assistant_text = t
                elif isinstance(message, ResultMessage):
                    total_cost = getattr(message, "total_cost_usd", 0.0) or 0.0
                    usage_details = _usage_from_result_message(message)
                    full = "\n".join(text_parts)
                    return (full, last_assistant_text or full)
            full = "\n".join(text_parts)
            return (full, last_assistant_text or full)

        response, final_output = await asyncio.wait_for(_collect(), timeout=timeout_seconds)
        if session_span is not None:
            try:
                turn_index = self._session_turn_count
                self._session_turn_count += 1
                turn_span = session_span.start_observation(
                    name="agent-turn",
                    as_type="span",
                    input=prompt[:2000],
                    metadata={"turn": turn_index},
                )
                # Generation span for this LLM turn (prompt -> response, cost)
                gen_span = turn_span.start_observation(
                    name="claude-turn",
                    as_type="generation",
                    input=prompt[:2000],
                    model=self._model,
                    metadata={"turn": turn_index},
                )
                gen_span.update(
                    output=response[:10000],
                    cost_details={"total_cost": total_cost},
                    usage_details=usage_details,
                )
                gen_span.end()
                # Tool spans: start on ToolUseBlock, end on ToolResultBlock
                pending_tools: Dict[str, Any] = {}
                for _msg, block in _iter_blocks(all_messages):
                    if isinstance(block, ToolUseBlock):
                        tool_name = getattr(block, "name", "tool")
                        tool_id = getattr(block, "id", None)
                        tool_inp = getattr(block, "input", None) or {}
                        obs = turn_span.start_observation(
                            name=tool_name,
                            as_type="tool",
                            input=tool_inp,
                            metadata={"tool_use_id": tool_id},
                        )
                        if tool_id is not None:
                            pending_tools[tool_id] = obs
                    elif isinstance(block, ToolResultBlock):
                        tid = getattr(block, "tool_use_id", None)
                        obs = pending_tools.pop(tid, None) if tid else None
                        if obs is not None:
                            content = getattr(block, "content", None)
                            obs.update(output=content)
                            obs.end()
                for obs in pending_tools.values():
                    obs.end()
                # Message spans (span = unit of work)
                for idx, msg in enumerate(all_messages):
                    payload = _message_to_langfuse_payload(msg)
                    msg_span = turn_span.start_observation(
                        name=f"message-{idx}-{payload.get('message_type', 'msg')}",
                        as_type="span",
                        input=payload,
                        metadata={"message_index": idx},
                    )
                    msg_span.end()
                turn_span.update(
                    output=response[:10000],
                    metadata={
                        "message_count": len(all_messages),
                        "messages": [_message_to_langfuse_payload(m) for m in all_messages],
                    },
                )
                turn_span.end()
                session_span.update(
                    output=response[:10000],
                    cost_details={"total_cost": total_cost},
                )
            except Exception as e:
                self._log.error("Error updating Langfuse turn/messages: %s", e)
        lf = _langfuse()
        if lf is not None:
            try:
                lf.flush()
            except Exception as e:
                self._log.error("Error flushing Langfuse: %s", e)
        self._log.info(
            "Agent response received (cost=$%.4f, %s, %d chars)",
            total_cost,
            _format_usage_log(usage_details),
            len(response),
        )
        self._log.debug("Response:\n%s", response[:1000])
        return (response, final_output)

    # -- high-level convenience methods ------------------------------------

    async def debug_failure(
        self,
        stage_name: str,
        job_name: str,
        logs: str,
        context: str = "",
    ) -> Tuple[str, str]:
        """Multi-turn debug session: analyse failure, fix code, verify."""
        safe = lambda s: re.sub(r"[^\w\-.]", "_", s)[:80]
        log_path = Path("/tmp") / f"debug_{safe(stage_name)}_{safe(job_name)}_{uuid.uuid4().hex}.log"
        log_path.write_text(logs, encoding="utf-8")
        self._log.info("Job logs saved to %s", log_path)

        initial_prompt = f"""\
A pipeline stage **{stage_name}** failed. The failing MLS job name is `{job_name}`.

## Job logs

Full job logs are in the file below (consider this file may be large!):

  {log_path}

## Additional context

{context or "No additional context."}

## Your task

1. Read the logs from the file above and identify the root cause of the failure.
2. If the failure is caused by a code bug in this repository, fix it.
   - Source code is in `src/`, training scripts in `scripts/`.
   - After fixing, run `git add -A && git commit -m "fix: <short description>"`.
3. If the failure is an infrastructure/transient issue (OOM, node failure, etc.),
   say so and recommend retrying.
4. Print a concise summary of what you found and what you did.
"""
        try:
            response, final_output = await self.open_session(
                initial_prompt,
                langfuse_context={
                    "operation": "debug",
                    "stage_name": stage_name,
                    "job_name": job_name,
                },
            )
            return (response, final_output)
        finally:
            await self.close_session()

    async def generate_hypothesis(
        self,
        goal: str,
        results_so_far: str = "",
    ) -> str:
        """Ask the agent to generate experiment hypotheses."""
        prompt = f"""\
## Project goal

{goal}

## Results so far

{results_so_far or "(no previous results)"}

## Your task

Based on the project goal and any previous results, generate 1-3 concrete
experiment hypotheses. For each hypothesis:

1. **Name**: short slug (lowercase, hyphenated).
2. **Hypothesis**: what you expect to happen and why.
3. **Approach**: what code changes / training configs are needed.
4. **Expected outcome**: what metrics should improve and by roughly how much.

Be specific and actionable. Prefer small, incremental experiments.
Print your hypotheses in a structured format.
"""
        response, _final = await self.run_oneshot(
            prompt,
            langfuse_context={"operation": "hypothesis"},
        )
        return response

    async def plan_experiment(
        self,
        hypothesis: str,
        experiment_slug: str,
    ) -> Tuple[str, str]:
        """Ask the agent to write a full experiment plan file.

        Uses multi-turn so the agent can read existing code and plans
        before writing.
        """
        prompt = f"""\
## Task: write an experiment plan

Create a detailed experiment plan for the following hypothesis and save it
to `experiments/{experiment_slug}.md`.

### Hypothesis

{hypothesis}

### Instructions

Follow the experiment plan format described in your system prompt. Specifically:

1. Read `experiments/example_exp.md` for the template.
2. Read `scripts/jobs/run_training.py` to understand existing experiment functions.
3. Write the plan to `experiments/{experiment_slug}.md` with only:
   - Hypothesis
   - Setup (default num_gpus, instance_type, artifact path, training function name)
   - Empty Results section
   - Conclusions placeholder
   - Changelog section
4. Do NOT include hyperparameters, jobs table, code changes, or expected outcomes.
5. Keep the description short and high-level.
6. After writing, run `git add experiments/{experiment_slug}.md && git commit -m "plan: {experiment_slug}"`.
7. Print a short summary of the plan.
"""
        try:
            response, final_output = await self.open_session(
                prompt,
                langfuse_context={
                    "operation": "plan",
                    "experiment_slug": experiment_slug,
                },
            )
            return (response, final_output)
        finally:
            await self.close_session()

    async def implement_experiment(
        self,
        experiment_slug: str,
    ) -> Tuple[str, str]:
        """Multi-turn session: implement code changes from an experiment plan."""
        plan = (Path(self.workdir) / "experiments" / f"{experiment_slug}.md").read_text(
            encoding="utf-8",
        )
        prompt = f"""\
## Task: implement experiment code changes

Below is the experiment plan. Implement all required code changes.

### Experiment plan

```markdown
{plan}
```

### Instructions

1. Read the experiment plan for the hypothesis and intended direction.
2. Read `scripts/jobs/run_training.py` to understand existing experiment configs.
3. Read the relevant source files before editing.
4. Implement changes in `src/my/` (models, trainer, etc.) as needed. Consider implementation efficiency: avoid for loops in training code and use vectorized operations where possible.
5. Add the experiment config to `scripts/jobs/run_training.py`:
   - Add a function (e.g. `{experiment_slug.replace("-", "_")}_experiments()`) that returns
     a list of experiment_config dicts.
   - Append a call to it in the `experiment_configs` list.
6. Treat `scripts/jobs/run_training.py` as the single source of truth for experiment design and hyperparameters.
7. Keep experiment markdown files lightweight; do not add jobs tables or detailed hyperparameters there.
8. After all changes, commit: `git add -A && git commit -m "feat: implement {experiment_slug}"`.
9. Print a short summary of all files changed.
"""
        try:
            response, final_output = await self.open_session(
                prompt,
                langfuse_context={
                    "operation": "implement",
                    "experiment_slug": experiment_slug,
                },
            )
            return (response, final_output)
        finally:
            await self.close_session()

    async def test_changes(self, experiment_slug: str) -> Tuple[str, str]:
        """Multi-turn session: create pytest tests and run sanity checks on implemented changes."""
        prompt = f"""\
## Task: test changes for experiment `{experiment_slug}`

### Instructions

1. Read the experiment plan at `experiments/{experiment_slug}.md`.
2. Create pytest tests in `./tests/` to validate the new code:
   - Add test modules/files under `./tests/` (e.g. `tests/test_<feature>.py`).
   - Tests should cover the main behavior added or changed for this experiment (imports, config loading, model/tokenizer building, or key functions).
   - Use pytest conventions; ensure tests are discoverable (e.g. `test_*.py` or `*_test.py`).
   - DO NOT write pytest tests for run_training.py and run_evaluation.py
3. Run the test suite:
   ```bash
   PYTHONPATH=./src pytest ./tests/ -v
   ```
4. Run the training script in dry-run mode to verify experiment configs:
   ```bash
   PYTHONPATH=./src python scripts/jobs/run_training.py --dry
   ```
5. Run the evaluation script in dry-run mode:
   ```bash
   PYTHONPATH=./src python scripts/jobs/run_evaluation.py --dry
   ```
6. If any step fails, fix the code or tests and re-run. Commit fixes (including new tests).
7. Print a short message summary: what passed, what failed, what was fixed, and which tests were added.

### Response format

At the end of your response, include a JSON block with your verdict:

```json
{{"verdict": "pass", "issues": []}}
```

- **verdict**: "pass" if all tests passed and no unresolved issues remain, or "fail" if there are unresolved errors
- **issues**: array of short descriptions of any unresolved problems (empty if verdict is "pass")
"""
        try:
            response, final_output = await self.open_session(
                prompt,
                langfuse_context={
                    "operation": "test",
                    "experiment_slug": experiment_slug,
                },
            )
            return (response, final_output)
        finally:
            await self.close_session()

    async def review_changes(self, experiment_slug: str) -> Tuple[str, str]:
        """Multi-turn session: review uncommitted or recent changes."""
        prompt = f"""\
## Task: review changes for experiment `{experiment_slug}`

### Instructions

1. Run `git diff HEAD~3` (or appropriate range) to see recent changes.
2. Read the experiment plan at `./experiments/{experiment_slug}.md`.
3. Check:
   - Do the code changes match what the plan specifies?
   - Are there any bugs, style issues, or missing pieces?
   - Is the experiment config in `run_training.py` correct?
   - Are batch sizes, gradient accumulation, and GPU counts consistent?
   - Check implementation efficiency: avoid for loops in training code and use vectorized operations where possible.
4. If issues are found, fix them and commit.
5. Print a short review summary: approved / changes made / blockers.

### Response format

At the end of your response, include a JSON block with your verdict:

```json
{{"verdict": "pass", "issues": []}}
```

- **verdict**: "pass" if no blocking issues remain (changes approved), or "fail" if there are critical bugs or blockers
- **issues**: array of short descriptions of any unresolved blocking problems (empty if verdict is "pass")
"""
        try:
            response, final_output = await self.open_session(
                prompt,
                langfuse_context={
                    "operation": "review",
                    "experiment_slug": experiment_slug,
                },
            )
            return (response, final_output)
        finally:
            await self.close_session()

    async def analyze_results(self, results_table: str, experiment_slug: str) -> Tuple[str, str]:
        """Analyse evaluation results and update experiment plan."""
        experiment_plan_path = f"experiments/{experiment_slug}.md"
        prompt = f"""\
The evaluation pipeline has finished. Here are the aggregated benchmark results:

```
{results_table}
```

## Experiment plan to update

**Explicit path to the experiment plan file:** `{experiment_plan_path}`

## Your task

1. Analyse the table: which experiments / models perform best on each benchmark?
2. Note any anomalies (unexpectedly low scores, missing evaluations).
3. Read and update the experiment plan at `{experiment_plan_path}`: fill in the
   **Results** and **Conclusions** sections with actual numbers.
4. Keep the experiment plan slim: do NOT add hyperparameters, jobs tables, or code-change details.
5. Commit the updated plan: `git add {experiment_plan_path} && git commit -m "results: update {experiment_slug}"`.
6. Suggest next steps (hyper-parameter changes, new experiments, further evaluation).
7. Print a short summary with your findings and recommendations. Format tables using Markdown with space padding for alignment.
"""
        try:
            response, final_output = await self.open_session(
                prompt,
                langfuse_context={
                    "operation": "analyze",
                    "experiment_slug": experiment_slug,
                },
            )
            return (response, final_output)
        finally:
            await self.close_session()

    async def reflect_on_pipeline(
        self,
        state_summary: str,
        workdir: str,
    ) -> str:
        """Read pipeline code and last run state, then propose improvements.

        No code changes are made. Returns a plain-text proposal.
        """
        prompt = f"""\
## Task: reflect on the research loop pipeline

You are analysing your own pipeline code (in `scripts/research_loop/`) and the
last pipeline run. Your goal is to identify concrete improvements.

**IMPORTANT: Do NOT make any code changes. Do NOT write, edit, or commit files.
Only read files and produce a written proposal.**

## Last pipeline run summary

{state_summary or "(no run state available)"}

## Instructions

1. Read the key pipeline files to understand the current implementation:
   - `scripts/research_loop/__main__.py`
   - `scripts/research_loop/pipeline.py`
   - `scripts/research_loop/agent.py`
   - `scripts/research_loop/stages/` (all stage files)
   - `scripts/research_loop/base.py`

2. Analyse the last run summary above: what stages ran, what succeeded or failed,
   any patterns in errors or retries.

3. Identify up to 5 concrete improvement proposals, covering any of:
   - Bugs or error-handling gaps
   - Prompt quality issues (agent prompts that are unclear or under-specified)
   - Missing features or pipeline gaps
   - Efficiency improvements (unnecessary retries, slow polls, etc.)
   - Robustness improvements (better state recovery, clearer logging, etc.)

4. For each proposal write:
   - **Title**: short name
   - **Problem**: what is wrong or missing
   - **Proposal**: specific change to make (file + rough approach)
   - **Priority**: high / medium / low

5. End with a one-paragraph executive summary.

Do not make any changes to the code. Only output the proposals.
"""
        response, _final = await self.run_oneshot(
            prompt,
            langfuse_context={"operation": "reflection"},
        )
        return response

    async def determine_pipeline_restart(
        self,
        state_summary: str,
        new_changes: str,
        completed_stage_names: List[str],
    ) -> Tuple[str, str, List[str], str]:
        """Determine from which stage to restart and rewrite experiment description.

        Returns (restart_from, experiment_changes, pending_jobs, pending_jobs_stage).
        pending_jobs_stage is "training" or "evaluation" (default "training") for
        which stage the pending job IDs belong to.
        """
        stages_list = (
            "planning, coding, testing, review, training, evaluation, results, analysis, reflection"
        )
        prompt = f"""\
The research pipeline is running. The user sent a new /experiment_changes request
while the pipeline was in progress. We need to decide from which stage to restart,
how to merge the new request with the current experiment description, and whether
the user specified any MLS job IDs to track (for training or evaluation stages).

## Pipeline stages (in order)

{stages_list}

- **planning**: create/update experiment plan in experiments/<slug>.md
- **coding**: implement code changes
- **testing**: run tests
- **review**: code review
- **training**: launch and wait for MLS training jobs
- **evaluation**: launch and wait for evaluation jobs
- **results**: aggregate results table
- **analysis**: analyze results and update experiment plan
- **reflection**: read pipeline code and last run, propose improvements (no code changes)

## Current pipeline state

{state_summary}

## Completed stages so far

{', '.join(completed_stage_names) or '(none)'}

## New user-requested changes

{new_changes}

## Your task

1. Decide from which stage the pipeline should restart. Consider: if the user
   asks for code or config changes, restart from "coding" or "planning"; if
   they only ask to re-run evaluation, "evaluation" may suffice; if they
   change the hypothesis, restart from "planning".
2. Rewrite the experiment description (experiment_changes) by merging the
   current context with the new user request. The result should be a single
   coherent description that incorporates both the existing state and the
   new changes.
3. If the user mentioned specific MLS job IDs to track (e.g. "track jobs abc-123, def-456"
   or "continue evaluation for jobs xyz"), include them in pending_jobs (array of
   strings). Otherwise use an empty array [].
4. Set pending_jobs_stage to "training" or "evaluation": which stage these jobs
   belong to. Default is "training" unless the user clearly refers to evaluation
   jobs (e.g. "evaluation jobs", "eval jobs", "track eval xyz").

Respond with a single JSON object (no markdown, no code fence), exactly:

{{"restart_from": "<stage_name>", "experiment_changes": "<merged description>", "pending_jobs": ["job_id_1", "job_id_2"], "pending_jobs_stage": "training"}}

Use one of the stage names: {stages_list}. The experiment_changes must be
plain text. pending_jobs must be a JSON array of zero or more job ID strings.
pending_jobs_stage must be either "training" or "evaluation".
"""
        response, _final = await self.run_oneshot(
            prompt,
            langfuse_context={"operation": "determine_pipeline_restart"},
        )
        response = response.strip()
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                data = json.loads(response[start:end])
                restart_from = data.get("restart_from", "planning")
                experiment_changes = data.get("experiment_changes", new_changes)
                raw_jobs = data.get("pending_jobs", [])
                pending_jobs = (
                    [str(j).strip() for j in raw_jobs if j]
                    if isinstance(raw_jobs, list)
                    else []
                )
                pending_jobs_stage = (data.get("pending_jobs_stage") or "training").strip().lower()
                if pending_jobs_stage not in ("training", "evaluation"):
                    pending_jobs_stage = "training"
                if restart_from not in [s.strip() for s in stages_list.split(",")]:
                    restart_from = "planning"
                return (
                    restart_from.strip(),
                    experiment_changes.strip(),
                    pending_jobs,
                    pending_jobs_stage,
                )
            except json.JSONDecodeError as e:
                self._log.warning("Failed to parse determine_pipeline_restart JSON: %s", e)
        return ("planning", new_changes, [], "training")

    async def decide_training_job_impact(
        self,
        failed_job_name: str,
        failed_job_status: str,
        debug_response: str,
        git_head_before: str,
        git_head_after: str,
        git_status_before: str,
        git_status_after: str,
        in_progress_jobs: List[Dict[str, Any]],
        jobs_table_text: str,
    ) -> Dict[str, Any]:
        """Decide if debug fix affects running jobs and which jobs to restart.

        Returns a dict with keys:
        - code_changed: bool
        - affects_running_jobs: bool
        - restart_jobs: list[str]
        - keep_jobs: list[str]
        - reason: str
        """
        prompt = f"""\
Training stage failed for job `{failed_job_name}` (status: `{failed_job_status}`), and a debug pass has just completed.
You must decide whether code was changed and exactly which currently running jobs must be restarted.

## Inputs

### Git state before debug
- HEAD: {git_head_before or "(empty)"}
- `git status --porcelain`:
{git_status_before or "(clean)"}

### Git state after debug
- HEAD: {git_head_after or "(empty)"}
- `git status --porcelain`:
{git_status_after or "(clean)"}

### Agent debug response
{debug_response or "(empty)"}

### In-progress training jobs (structured)
{json.dumps(in_progress_jobs, ensure_ascii=False, indent=2)}

### `mls job table --limit 10 --description <filter>` output
{jobs_table_text or "(empty)"}

## Task

1. Determine if relevant code/config changed (`code_changed`).
2. Determine if those changes can affect any currently running training jobs (`affects_running_jobs`).
3. Output exact job names to restart (`restart_jobs`) and to keep running (`keep_jobs`).
4. `restart_jobs` and `keep_jobs` must be disjoint and only contain names from the in-progress job list.

Respond with a single JSON object only:
{{
  "code_changed": true,
  "affects_running_jobs": true,
  "restart_jobs": ["job-a", "job-b"],
  "keep_jobs": ["job-c"],
  "reason": "short explanation"
}}
"""
        response, _final = await self.run_oneshot(
            prompt,
            langfuse_context={"operation": "decide_training_job_impact"},
        )
        response = response.strip()
        start = response.find("{")
        end = response.rfind("}") + 1

        in_progress_names = [
            str(j.get("job_name", "")).strip() for j in in_progress_jobs if j.get("job_name")
        ]
        in_progress_set = set(in_progress_names)

        fallback_code_changed = (
            bool(git_head_before) and bool(git_head_after) and git_head_before != git_head_after
        ) or (git_status_before != git_status_after)
        fallback_restart = sorted(in_progress_set) if fallback_code_changed else []
        fallback_keep = sorted(in_progress_set - set(fallback_restart))
        fallback = {
            "code_changed": fallback_code_changed,
            "affects_running_jobs": bool(fallback_restart),
            "restart_jobs": fallback_restart,
            "keep_jobs": fallback_keep,
            "reason": "Fallback decision used due to parse/validation failure",
        }

        if start < 0 or end <= start:
            return fallback

        try:
            data = json.loads(response[start:end])
        except json.JSONDecodeError:
            return fallback

        code_changed = bool(data.get("code_changed", False))
        affects_running_jobs = bool(data.get("affects_running_jobs", False))

        raw_restart = data.get("restart_jobs", [])
        raw_keep = data.get("keep_jobs", [])
        reason = str(data.get("reason", "")).strip()

        restart_jobs = (
            [str(x).strip() for x in raw_restart if str(x).strip() in in_progress_set]
            if isinstance(raw_restart, list)
            else []
        )
        keep_jobs = (
            [str(x).strip() for x in raw_keep if str(x).strip() in in_progress_set]
            if isinstance(raw_keep, list)
            else []
        )

        # Normalize to disjoint partition over known running jobs.
        restart_set = set(restart_jobs)
        keep_set = set(keep_jobs) - restart_set
        unassigned = in_progress_set - restart_set - keep_set
        keep_set |= unassigned

        if code_changed and not restart_set and in_progress_set and affects_running_jobs:
            restart_set = set(in_progress_set)
            keep_set = set()

        return {
            "code_changed": code_changed,
            "affects_running_jobs": bool(restart_set) if code_changed else False,
            "restart_jobs": sorted(restart_set),
            "keep_jobs": sorted(keep_set),
            "reason": reason,
        }
