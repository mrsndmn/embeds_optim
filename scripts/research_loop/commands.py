"""Telegram command dispatch loop — polls for updates and handles 22+ bot commands."""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .base import PipelineContext, PipelineState, list_experiment_plans, setup_logging
from .project_config import ProjectConfig, ProjectRegistry
from .bot_state import (
    add_whitelisted_user_id,
    ensure_state_for_slug,
    load_bot_state,
    load_bot_state_full,
    load_whitelisted_user_ids,
    remove_whitelisted_user_id,
    save_bot_state,
    state_indicates_in_progress,
)
from .cli import ALL_STAGES, DEFAULT_STAGES, STAGE_MAP, resolve_stages
from .command_log import CommandLog
from .mls_queries import fetch_gpu_instance_types, fetch_jobs_list
from .s3_backup import (
    collect_running_s3_backups,
    kill_s3_backups,
    list_s3_backups,
    pop_finished_s3_backups,
    start_s3_backup,
)
from .status_formatter import format_status
from .telegram_notify import (
    get_telegram_admin_user_ids,
    get_updates,
    HELP_MESSAGE,
    init_bot_username,
    parse_disable_stage_command,
    parse_enable_stage_command,
    parse_experiment_changes_command,
    parse_experiment_command,
    parse_experiment_list_command,
    parse_gpus_command,
    parse_help_command,
    parse_jobs_list_command,
    parse_kill_command,
    parse_kill_q_command,
    parse_kill_self_command,
    parse_kill_s3_bakup_command,
    parse_list_stages_command,
    parse_model_command,
    parse_q_command,
    parse_restart_command,
    parse_s3_backup_command,
    parse_s3_backup_list_command,
    parse_self_command,
    parse_status_command,
    parse_unwhitelist_command,
    parse_whitelist_command,
    send_telegram_reply,
    send_telegram_reply_html,
    send_telegram_reply_markdown,
    set_message_reaction,
    strip_bot_mention,
)
from .workers import run_experiment_worker, run_q_worker, run_self_worker

logger = logging.getLogger("pipeline")

# Exit code when /restart is requested; run under a supervisor that restarts on this code
RESTART_EXIT_CODE = 77


@dataclass
class ProjectCommandState:
    """Per-project state for the Telegram command loop.

    Each project maintains its own experiment worker, q/self workers, and counters.
    """

    project_config: ProjectConfig
    """The project configuration."""

    experiment_proc: Optional[multiprocessing.Process] = None
    """Currently running experiment worker process."""

    update_queue: Optional[multiprocessing.Queue] = None
    """Queue for sending updates to the experiment worker."""

    q_procs: List[tuple[int, multiprocessing.Process, str, int, str]] = field(default_factory=list)
    """List of (req_number, process, query_text, message_id, model) for /q commands."""

    self_procs: List[tuple[int, multiprocessing.Process, str, int, str]] = field(default_factory=list)
    """List of (req_number, process, query_text, message_id, model) for /self commands."""

    current_experiment_slug: str = ""
    """Current experiment slug for this project."""

    q_counter: int = 0
    """Monotonically increasing request number for /q commands."""

    self_counter: int = 0
    """Monotonically increasing request number for /self commands."""

    experiment_model: str = "sonnet"
    """Claude model used by the experiment worker."""


def _kill_worker_processes(
    kill_arg: int | str,
    procs: List[tuple[int, multiprocessing.Process, str, int, str]],
    command_label: str,
    token: str,
    chat_id: str,
    message_id: int,
) -> List[tuple[int, multiprocessing.Process, str, int, str]]:
    """Kill worker process(es) for /kill_q or /kill_self and send Telegram replies.

    Args:
        kill_arg: ``"all"`` to kill all (or single if only one), or an ``int`` request number.
        procs: Current list of ``(req_number, Process, query, msg_id, model)`` tuples.
        command_label: Human-readable label, e.g. ``"/q"`` or ``"/self"``.
        token: Telegram bot token.
        chat_id: Telegram chat ID.
        message_id: Message ID to reply to.

    Returns:
        Updated *procs* list with killed entries removed.
    """
    alive = [e for e in procs if e[1].is_alive()]
    kill_command = f"/kill_{command_label.lstrip('/')}"
    handler_name = command_label.lstrip("/").capitalize()

    if not alive:
        send_telegram_reply(
            token, chat_id, f"No {command_label} handlers running.",
            reply_to_message_id=message_id,
        )
        return procs

    if isinstance(kill_arg, int):
        # Kill specific request by number
        target = [e for e in alive if e[0] == kill_arg]
        if target:
            target[0][1].terminate()
            target[0][1].join(timeout=10)
            procs = [e for e in procs if e[0] != kill_arg]
            send_telegram_reply(
                token, chat_id, f"{handler_name} handler #{kill_arg} killed.",
                reply_to_message_id=message_id,
            )
        else:
            nums = ", ".join(f"#{e[0]}" for e in alive)
            send_telegram_reply(
                token, chat_id,
                f"No {command_label} handler #{kill_arg}. Running: {nums}",
                reply_to_message_id=message_id,
            )
    else:
        # kill_arg == "all"
        if len(alive) > 1:
            nums = ", ".join(f"#{e[0]}" for e in alive)
            send_telegram_reply(
                token, chat_id,
                f"Multiple {command_label} running ({nums}). Specify number: {kill_command} N",
                reply_to_message_id=message_id,
            )
        else:
            alive[0][1].terminate()
            alive[0][1].join(timeout=10)
            procs = [e for e in procs if e[0] != alive[0][0]]
            send_telegram_reply(
                token, chat_id, f"{handler_name} handler #{alive[0][0]} killed.",
                reply_to_message_id=message_id,
            )

    return procs


async def run_telegram_command_loop(
    args,
    registry: ProjectRegistry,
) -> None:
    """Main Telegram polling loop — dispatches all bot commands.

    Called from ``async_main`` when no ``--experiment-changes`` / ``--start-from``
    are given on the CLI (i.e. the bot is in "polling" mode).

    Args:
        args: CLI arguments (contains profile, poll_interval, job_timeout, max_retries, experiment_goal)
        registry: ProjectRegistry containing all projects to manage
    """
    # Initialize per-project state
    project_states: Dict[str, ProjectCommandState] = {}

    for project_config in registry.all_configs():
        workdir = project_config.workdir
        chat_id = project_config.telegram_chat_id

        # Load or initialize experiment slug for this project
        current_experiment_slug = load_bot_state(workdir) or project_config.config.project_slug
        save_bot_state(workdir, current_experiment_slug=current_experiment_slug)
        logger.info(
            "[%s] Project initialized: workdir=%s chat_id=%s experiment=%s",
            project_config.project_id, workdir, chat_id, current_experiment_slug
        )

        # Create state for this project
        project_states[chat_id] = ProjectCommandState(
            project_config=project_config,
            current_experiment_slug=current_experiment_slug,
        )

    # Get a token for bot initialization (use first project's token, they should all be same)
    # All projects should use the same bot token (added to different chats)
    first_project = registry.all_configs()[0]
    token = first_project.telegram_bot_token

    # Fetch and cache bot username via getMe (once at startup) so we can
    # strip @bot_username from commands like /restart@arkhipd_bot
    if token:
        bot_uname = init_bot_username(token)
        if bot_uname:
            logger.info("Bot username: @%s", bot_uname)
        else:
            logger.warning("Could not fetch bot username via getMe; @mention stripping disabled")

    # Main admin user IDs from environment (have all permissions including /whitelist)
    main_admin_user_ids = get_telegram_admin_user_ids()
    if main_admin_user_ids:
        logger.info("Main admin user IDs (from env): %s", sorted(main_admin_user_ids))

    # For each project, check if there's a pipeline to resume on startup
    for chat_id, state in project_states.items():
        workdir = state.project_config.workdir
        python_executable = state.project_config.python_executable
        current_experiment_slug = state.current_experiment_slug

        # If state file indicates pipeline was in progress (e.g. bot restarted), resume it
        # only if there were experiment changes requested
        startup_state = PipelineState.load(workdir)
        if (
            startup_state is not None
            and state_indicates_in_progress(startup_state)
            and startup_state.experiment_slug == current_experiment_slug
            and startup_state.experiment_changes.strip()  # Only resume if changes were requested
        ):
            logger.info(
                "[%s] Resuming in-progress pipeline on startup: experiment=%s current_stage=%s",
                state.project_config.project_id,
                startup_state.experiment_slug,
                startup_state.current_stage,
            )
            state.update_queue = multiprocessing.Queue()
            state.experiment_model = startup_state.claude_model
            state.experiment_proc = multiprocessing.Process(
                target=run_experiment_worker,
                args=(
                    workdir,
                    python_executable,
                    startup_state.experiment_slug,
                    startup_state.experiment_changes,
                    startup_state.experiment_goal,
                    args.profile,
                    args.poll_interval,
                    args.job_timeout,
                    args.max_retries,
                    state.update_queue,
                    token,
                    chat_id,
                    True,  # resume_from_state
                    state.experiment_model,
                    state.project_config.system_prompt_override,
                    state.project_config.project_id,
                    state.project_config.config,
                ),
            )
            state.experiment_proc.start()
            # Send /status-like message on startup resume
            if token and chat_id:
                status_text = format_status(
                    workdir, state.experiment_proc, state.experiment_model,
                    state.q_procs, state.self_procs, current_experiment_slug, args.profile,
                )
                status_text = "\U0001f504 <b>Bot restarted — resuming pipeline</b>\n\n" + status_text
                send_telegram_reply_html(token, chat_id, status_text)
        elif (
            startup_state is not None
            and state_indicates_in_progress(startup_state)
            and startup_state.experiment_slug == current_experiment_slug
            and not startup_state.experiment_changes.strip()
        ):
            logger.info(
                "[%s] Clearing stale in-progress state on startup (no experiment changes): experiment=%s",
                state.project_config.project_id,
                startup_state.experiment_slug,
            )
            # Clear the state since there were no changes requested
            startup_state.current_stage = None
            startup_state.current_attempt = 1
            startup_state.pending_jobs = []
            startup_state.save(workdir)

        # Send /status-like message on startup when no pipeline was resumed
        if state.experiment_proc is None and token and chat_id:
            status_text = format_status(
                workdir, state.experiment_proc, state.experiment_model,
                state.q_procs, state.self_procs, current_experiment_slug, args.profile,
            )
            status_text = "\U0001f504 <b>Bot restarted</b>\n\n" + status_text
            send_telegram_reply_html(token, chat_id, status_text)

    # Prime offset so we only process messages sent after pipeline started
    # We use a shared offset across all chats since getUpdates returns global updates
    offset = 0
    for chat_id in project_states.keys():
        offset, _ = get_updates(token, chat_id, 0, timeout_sec=0)

    # Create command logs per project
    cmd_logs: Dict[str, CommandLog] = {
        chat_id: CommandLog(state.project_config.workdir)
        for chat_id, state in project_states.items()
    }

    poll_timeout = 30
    backup_check_interval_sec = 1 * 60
    next_backup_check_at = time.monotonic() + backup_check_interval_sec

    while True:
        # Clean up finished processes for all projects
        for chat_id, state in project_states.items():
            # Clean up experiment worker if finished
            if state.experiment_proc is not None and not state.experiment_proc.is_alive():
                state.experiment_proc.join()
                state.experiment_proc = None

            # Clean up finished /q processes
            alive_q: List[tuple[int, multiprocessing.Process, str, int, str]] = []
            for entry in state.q_procs:
                if entry[1].is_alive():
                    alive_q.append(entry)
                else:
                    entry[1].join()
            state.q_procs = alive_q

            # Clean up finished /self processes
            alive_self: List[tuple[int, multiprocessing.Process, str, int, str]] = []
            for entry in state.self_procs:
                if entry[1].is_alive():
                    alive_self.append(entry)
                else:
                    entry[1].join()
            state.self_procs = alive_self

        # Check for finished S3 backups across all projects
        now = time.monotonic()
        if now >= next_backup_check_at:
            for chat_id, proj_state in project_states.items():
                workdir = proj_state.project_config.workdir
                current_experiment_slug = proj_state.current_experiment_slug
                pipeline_state = PipelineState.load(workdir)
                if (
                    pipeline_state is not None
                    and pipeline_state.experiment_slug == current_experiment_slug
                    and pipeline_state.s3_backups
                ):
                    finished = pop_finished_s3_backups(pipeline_state)
                    if finished:
                        pipeline_state.save(workdir)
                        for item in finished:
                            send_telegram_reply(
                                token,
                                chat_id,
                                "S3 backup finished.\n"
                                f"pid={item.get('pid', '—')}\n"
                                f"target={item.get('s3_uri', '—')}",
                            )
            next_backup_check_at = time.monotonic() + backup_check_interval_sec

        # Poll for messages from each project's chat
        # We collect all messages first, then process them
        all_messages: List[tuple[str, str, int, Optional[int]]] = []  # (chat_id, text, message_id, user_id)
        for chat_id in project_states.keys():
            offset, messages = get_updates(token, chat_id, offset, timeout_sec=poll_timeout)
            for text, message_id, user_id in messages:
                all_messages.append((chat_id, text, message_id, user_id))

        # Process all messages
        for chat_id, raw_text, message_id, user_id in all_messages:
            # Route message to the correct project
            state = project_states.get(chat_id)
            if state is None:
                logger.debug("Ignoring message from unknown chat_id=%s", chat_id)
                continue

            # Get project-specific variables
            workdir = state.project_config.workdir
            python_executable = state.project_config.python_executable
            current_experiment_slug = state.current_experiment_slug
            cmd_log = cmd_logs[chat_id]

            # Access control: determine if user is main admin or whitelisted
            is_main_admin = main_admin_user_ids and str(user_id) in main_admin_user_ids
            whitelisted_user_ids = load_whitelisted_user_ids(workdir)
            is_whitelisted = str(user_id) in whitelisted_user_ids
            is_authorized = is_main_admin or is_whitelisted

            # If main admins are configured and user is neither admin nor whitelisted, ignore
            if main_admin_user_ids and not is_authorized:
                logger.debug("Ignoring message from unauthorized user_id=%s", user_id)
                continue

            # Strip @bot_username from commands (e.g. /restart@arkhipd_bot -> /restart)
            text = strip_bot_mention(raw_text)

            if parse_help_command(text):
                cmd_log.log_simple_command("/help", text, message_id, user_id)
                send_telegram_reply(
                    token, chat_id, HELP_MESSAGE.strip(),
                    reply_to_message_id=message_id,
                )
                continue

            # Whitelist management (main admin only)
            user_id_to_whitelist = parse_whitelist_command(text)
            if user_id_to_whitelist is not None:
                if not is_main_admin:
                    send_telegram_reply(
                        token, chat_id,
                        "⛔ /whitelist is restricted to main admin users only.",
                        reply_to_message_id=message_id,
                    )
                    continue
                cmd_log.log_simple_command("/whitelist", text, message_id, user_id)
                add_whitelisted_user_id(workdir, user_id_to_whitelist)
                send_telegram_reply(
                    token, chat_id,
                    f"✅ User {user_id_to_whitelist} added to whitelist. "
                    f"They can now use all bot commands except admin-only commands (/restart, /self, /whitelist, /unwhitelist).",
                    reply_to_message_id=message_id,
                )
                continue

            user_id_to_unwhitelist = parse_unwhitelist_command(text)
            if user_id_to_unwhitelist is not None:
                if not is_main_admin:
                    send_telegram_reply(
                        token, chat_id,
                        "⛔ /unwhitelist is restricted to main admin users only.",
                        reply_to_message_id=message_id,
                    )
                    continue
                cmd_log.log_simple_command("/unwhitelist", text, message_id, user_id)
                remove_whitelisted_user_id(workdir, user_id_to_unwhitelist)
                send_telegram_reply(
                    token, chat_id,
                    f"✅ User {user_id_to_unwhitelist} removed from whitelist.",
                    reply_to_message_id=message_id,
                )
                continue

            if parse_experiment_list_command(text):
                cmd_log.log_simple_command("/experiment_list", text, message_id, user_id)
                slugs = list_experiment_plans(workdir)
                if not slugs:
                    msg = "No experiments found (no experiments/*.md files, or only example_exp)."
                else:
                    lines = [f"Experiments ({len(slugs)}):"]
                    for s in slugs:
                        mark = " ← current" if s == current_experiment_slug else ""
                        lines.append(f"  • {s}{mark}")
                    msg = "\n".join(lines)
                send_telegram_reply(
                    token,
                    chat_id,
                    msg,
                    reply_to_message_id=message_id,
                )
                continue

            experiment_slug_arg = parse_experiment_command(text)
            if experiment_slug_arg is not None:
                cmd_log.log_simple_command("/experiment", text, message_id, user_id)
                state.current_experiment_slug = experiment_slug_arg
                current_experiment_slug = experiment_slug_arg
                save_bot_state(workdir, current_experiment_slug=current_experiment_slug)
                slugs = list_experiment_plans(workdir)
                note = " (no experiments/*.md yet)" if current_experiment_slug not in slugs else ""
                send_telegram_reply(
                    token,
                    chat_id,
                    f"Current experiment set to `{current_experiment_slug}`.{note}",
                    reply_to_message_id=message_id,
                )
                continue

            model_choice = parse_model_command(text)
            if model_choice is not None:
                cmd_log.log_simple_command("/model", text, message_id, user_id)
                pipeline_state = ensure_state_for_slug(workdir, current_experiment_slug)
                pipeline_state.claude_model = model_choice
                pipeline_state.save(workdir)
                send_telegram_reply(
                    token,
                    chat_id,
                    f"Claude code agent model set to `{model_choice}`. "
                    "Next pipeline run and /q will use it.",
                    reply_to_message_id=message_id,
                )
                continue

            if parse_kill_command(text):
                cmd_log.log_simple_command("/kill", text, message_id, user_id)
                if state.experiment_proc is not None and state.experiment_proc.is_alive():
                    state.experiment_proc.terminate()
                    state.experiment_proc.join(timeout=10)
                    state.experiment_proc = None
                pipeline_state = PipelineState.load(workdir)
                if pipeline_state is not None:
                    backups = list(pipeline_state.s3_backups)
                    pipeline_state.current_stage = None
                    pipeline_state.current_attempt = 1
                    pipeline_state.completed_stages = {}
                    pipeline_state.pending_jobs = []
                    pipeline_state.experiment_changes = ""
                    pipeline_state.s3_backups = backups
                    pipeline_state.save(workdir)
                else:
                    PipelineState.clear(workdir)
                send_telegram_reply(
                    token, chat_id, "Experiment handler killed and pipeline state cleaned.",
                    reply_to_message_id=message_id,
                )
                continue

            kill_q_arg = parse_kill_q_command(text)
            if kill_q_arg is not None:
                cmd_log.log_simple_command("/kill_q", text, message_id, user_id)
                state.q_procs = _kill_worker_processes(
                    kill_q_arg, state.q_procs, "/q", token, chat_id, message_id,
                )
                continue

            kill_self_arg = parse_kill_self_command(text)
            if kill_self_arg is not None:
                cmd_log.log_simple_command("/kill_self", text, message_id, user_id)
                state.self_procs = _kill_worker_processes(
                    kill_self_arg, state.self_procs, "/self", token, chat_id, message_id,
                )
                continue

            if parse_status_command(text):
                cmd_log.log_simple_command("/status", text, message_id, user_id)
                status_text = format_status(
                    workdir, state.experiment_proc, state.experiment_model,
                    state.q_procs, state.self_procs, current_experiment_slug, args.profile,
                )
                send_telegram_reply_html(
                    token, chat_id, status_text,
                    reply_to_message_id=message_id,
                )
                continue

            if parse_restart_command(text):
                # /restart is admin-only
                if not is_main_admin:
                    send_telegram_reply(
                        token, chat_id,
                        "⛔ /restart is restricted to main admin users only.",
                        reply_to_message_id=message_id,
                    )
                    continue
                cmd_log.log_simple_command("/restart", text, message_id, user_id)

                # Graceful restart: check if pipeline is between stages or if handlers are running
                pipeline_state = PipelineState.load(workdir)
                is_pipeline_running = (
                    state.experiment_proc is not None
                    and state.experiment_proc.is_alive()
                )
                is_pipeline_between_stages = (
                    pipeline_state is not None
                    and pipeline_state.current_stage is None
                    and not pipeline_state.pending_jobs
                )
                alive_q = [e for e in state.q_procs if e[1].is_alive()]
                alive_self = [e for e in state.self_procs if e[1].is_alive()]
                has_running_handlers = bool(alive_q or alive_self)

                # If safe to restart immediately, do it
                if not is_pipeline_running and not has_running_handlers:
                    send_telegram_reply(
                        token,
                        chat_id,
                        "Restarting\u2026 (supervisor will start the bot again).",
                        reply_to_message_id=message_id,
                    )
                    logger.info("Restart requested via /restart, exiting with code %s", RESTART_EXIT_CODE)
                    sys.exit(RESTART_EXIT_CODE)

                # Otherwise, queue the restart request
                bot_state = load_bot_state_full(workdir)
                pending_restart = list(bot_state.get("pending_restart_requests") or [])
                pending_restart.append({
                    "message_id": message_id,
                    "user_id": user_id,
                    "chat_id": chat_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                save_bot_state(workdir, pending_restart_requests=pending_restart)

                status_parts = []
                if is_pipeline_running:
                    status_parts.append("• Pipeline is running")
                if has_running_handlers:
                    handler_names = []
                    if alive_q:
                        handler_names.append(f"/q ({len(alive_q)})")
                    if alive_self:
                        handler_names.append(f"/self ({len(alive_self)})")
                    status_parts.append(f"• Active handlers: {', '.join(handler_names)}")

                send_telegram_reply(
                    token,
                    chat_id,
                    "⏳ Restart queued. Waiting for safe state:\n" + "\n".join(status_parts) +
                    "\n\nThe bot will restart automatically when:\n"
                    "• Pipeline reaches a stable state (between stages)\n"
                    "• All /q and /self handlers finish\n"
                    "• New requests during this time will be queued",
                    reply_to_message_id=message_id,
                )
                continue

            stage_to_disable = parse_disable_stage_command(text)
            if stage_to_disable is not None:
                cmd_log.log_simple_command("/disable_stage", text, message_id, user_id)
                stage_lower = stage_to_disable.strip().lower()
                if stage_lower not in ALL_STAGES:
                    send_telegram_reply(
                        token,
                        chat_id,
                        f"Unknown stage: {stage_to_disable!r}. Use /list_stages to see valid stages.",
                        reply_to_message_id=message_id,
                    )
                else:
                    bot_state = load_bot_state_full(workdir)
                    disabled = list(bot_state.get("disabled_stages") or [])
                    if stage_lower not in disabled:
                        disabled.append(stage_lower)
                        save_bot_state(workdir, disabled_stages=disabled)
                    send_telegram_reply(
                        token,
                        chat_id,
                        f"Stage '{stage_lower}' disabled. It will be skipped on the next pipeline run.",
                        reply_to_message_id=message_id,
                    )
                continue

            stage_to_enable = parse_enable_stage_command(text)
            if stage_to_enable is not None:
                cmd_log.log_simple_command("/enable_stage", text, message_id, user_id)
                stage_lower = stage_to_enable.strip().lower()
                if stage_lower not in ALL_STAGES:
                    send_telegram_reply(
                        token,
                        chat_id,
                        f"Unknown stage: {stage_to_enable!r}. Use /list_stages to see valid stages.",
                        reply_to_message_id=message_id,
                    )
                else:
                    bot_state = load_bot_state_full(workdir)
                    disabled = list(bot_state.get("disabled_stages") or [])
                    if stage_lower in disabled:
                        disabled.remove(stage_lower)
                        save_bot_state(workdir, disabled_stages=disabled)
                        send_telegram_reply(
                            token,
                            chat_id,
                            f"Stage '{stage_lower}' enabled. It will run on the next pipeline run.",
                            reply_to_message_id=message_id,
                        )
                    else:
                        send_telegram_reply(
                            token,
                            chat_id,
                            f"Stage '{stage_lower}' is not disabled (already enabled).",
                            reply_to_message_id=message_id,
                        )
                continue

            if parse_list_stages_command(text):
                cmd_log.log_simple_command("/list_stages", text, message_id, user_id)
                bot_state = load_bot_state_full(workdir)
                disabled_set = set(bot_state.get("disabled_stages") or [])
                lines = ["Pipeline stages (* = disabled):"]
                for name in ALL_STAGES:
                    mark = " (*)" if name in disabled_set else ""
                    lines.append(f"  {name}{mark}")
                send_telegram_reply(
                    token,
                    chat_id,
                    "\n".join(lines),
                    reply_to_message_id=message_id,
                )
                continue

            jobs_list_args = parse_jobs_list_command(text)
            if jobs_list_args is not None:
                cmd_log.log_simple_command("/jobs_list", text, message_id, user_id)
                limit, filter_str = jobs_list_args
                ok, result = fetch_jobs_list(args.profile, limit, filter_str)
                if not ok:
                    send_telegram_reply(
                        token,
                        chat_id,
                        result,
                        reply_to_message_id=message_id,
                    )
                else:
                    # Send as markdown table (will be rendered as image by send_telegram_reply_markdown)
                    send_telegram_reply_markdown(
                        token,
                        chat_id,
                        result,
                        reply_to_message_id=message_id,
                        highlight_max=False,
                    )
                continue

            if parse_gpus_command(text):
                cmd_log.log_simple_command("/gpus", text, message_id, user_id)
                ok, result = fetch_gpu_instance_types(args.profile)
                if not ok:
                    send_telegram_reply(
                        token,
                        chat_id,
                        result,
                        reply_to_message_id=message_id,
                    )
                else:
                    # Send as markdown table (will be rendered as image)
                    send_telegram_reply_markdown(
                        token,
                        chat_id,
                        result,
                        reply_to_message_id=message_id,
                        highlight_max=False,
                    )
                continue

            if parse_s3_backup_command(text):
                cmd_log.log_simple_command("/s3_backup", text, message_id, user_id)
                pipeline_state = ensure_state_for_slug(workdir, current_experiment_slug)
                running_backups = collect_running_s3_backups(pipeline_state)
                if running_backups:
                    pids = [str(b.get("pid", "?")) for b in running_backups]
                    send_telegram_reply(
                        token,
                        chat_id,
                        f"Backup already running (pid={', '.join(pids)}). "
                        "Use /kill_s3_backup to stop it first.",
                        reply_to_message_id=message_id,
                    )
                    continue
                pid, cmd, s3_uri = start_s3_backup(
                    workdir, current_experiment_slug, python_executable
                )
                s3_dir = s3_uri.rsplit("/", 1)[0] + "/"
                pipeline_state.s3_backups.append(
                    {
                        "pid": pid,
                        "command": cmd,
                        "s3_uri": s3_uri,
                        "s3_dir": s3_dir,
                        "started_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                pipeline_state.save(workdir)
                send_telegram_reply(
                    token,
                    chat_id,
                    "Started detached S3 backup process.\n"
                    f"pid={pid}\n"
                    f"directory={s3_dir}\n"
                    f"target={s3_uri}\n"
                    f"cmd={cmd}",
                    reply_to_message_id=message_id,
                )
                continue

            if parse_kill_s3_bakup_command(text):
                cmd_log.log_simple_command("/kill_s3_backup", text, message_id, user_id)
                pipeline_state = ensure_state_for_slug(workdir, current_experiment_slug)
                collect_running_s3_backups(pipeline_state)
                killed, alive = kill_s3_backups(pipeline_state)
                pipeline_state.s3_backups = []
                pipeline_state.save(workdir)
                msg = f"S3 backup processes killed: {killed}."
                if alive:
                    msg += f"\nStill alive: {', '.join(str(x) for x in alive)}"
                send_telegram_reply(
                    token,
                    chat_id,
                    msg,
                    reply_to_message_id=message_id,
                )
                continue

            if parse_s3_backup_list_command(text):
                cmd_log.log_simple_command("/s3_backup_list", text, message_id, user_id)
                ok, msg = list_s3_backups(current_experiment_slug, python_executable)
                send_telegram_reply(
                    token,
                    chat_id,
                    msg,
                    reply_to_message_id=message_id,
                )
                continue

            question = parse_q_command(text)
            if question is not None:
                # Check for duplicate running q command with same description
                alive_q_procs = [e for e in state.q_procs if e[1].is_alive()]
                duplicate = next((e for e in alive_q_procs if e[2] == question), None)
                if duplicate:
                    send_telegram_reply(
                        token, chat_id,
                        f"Q handler #{duplicate[0]} is already running with the same query. "
                        "Wait for it to finish or use /kill_q to stop it first.",
                        reply_to_message_id=message_id,
                    )
                    continue

                # Check if restart is pending - queue the request
                bot_state = load_bot_state_full(workdir)
                if bot_state.get("pending_restart_requests"):
                    send_telegram_reply(
                        token, chat_id,
                        "⏳ Restart is pending. Your /q request will be queued and processed after restart.",
                        reply_to_message_id=message_id,
                    )
                    # TODO: implement request queuing
                    continue

                set_message_reaction(token, chat_id, message_id)
                state.q_counter += 1
                logger.info("[%s] Received /q #%d: %s", state.project_config.project_id, state.q_counter, question[:200])
                pipeline_state = PipelineState.load(workdir)
                _model = pipeline_state.claude_model if (pipeline_state and pipeline_state.experiment_slug == current_experiment_slug) else "sonnet"
                proc = multiprocessing.Process(
                    target=run_q_worker,
                    args=(
                        workdir,
                        python_executable,
                        question,
                        message_id,
                        token,
                        chat_id,
                        _model,
                        user_id,
                    ),
                )
                proc.start()
                state.q_procs.append((state.q_counter, proc, question, message_id, _model))
                continue

            self_query = parse_self_command(text)
            if self_query is not None:
                # /self is admin-only
                if not is_main_admin:
                    send_telegram_reply(
                        token, chat_id,
                        "⛔ /self is restricted to main admin users only.",
                        reply_to_message_id=message_id,
                    )
                    continue

                # Check for duplicate running self command with same description
                alive_self_procs = [e for e in state.self_procs if e[1].is_alive()]
                duplicate = next((e for e in alive_self_procs if e[2] == self_query), None)
                if duplicate:
                    send_telegram_reply(
                        token, chat_id,
                        f"Self handler #{duplicate[0]} is already running with the same query. "
                        "Wait for it to finish or use /kill_self to stop it first.",
                        reply_to_message_id=message_id,
                    )
                    continue

                # Check if restart is pending - queue the request
                bot_state = load_bot_state_full(workdir)
                if bot_state.get("pending_restart_requests"):
                    send_telegram_reply(
                        token, chat_id,
                        "⏳ Restart is pending. Your /self request will be queued and processed after restart.",
                        reply_to_message_id=message_id,
                    )
                    # TODO: implement request queuing
                    continue

                set_message_reaction(token, chat_id, message_id)
                state.self_counter += 1
                logger.info("[%s] Received /self #%d: %s", state.project_config.project_id, state.self_counter, self_query[:200])
                pipeline_state = PipelineState.load(workdir)
                _model = pipeline_state.claude_model if (pipeline_state and pipeline_state.experiment_slug == current_experiment_slug) else "sonnet"
                proc = multiprocessing.Process(
                    target=run_self_worker,
                    args=(
                        workdir,
                        python_executable,
                        self_query,
                        message_id,
                        token,
                        chat_id,
                        _model,
                        user_id,
                    ),
                )
                proc.start()
                state.self_procs.append((state.self_counter, proc, self_query, message_id, _model))
                continue

            desc = parse_experiment_changes_command(text)
            if desc is not None:
                cmd_log.log_simple_command("/experiment_changes", text, message_id, user_id)
                set_message_reaction(token, chat_id, message_id)
                logger.info("[%s] Received /experiment_changes: %s", state.project_config.project_id, desc[:200])
                if state.experiment_proc is not None and state.experiment_proc.is_alive():
                    if state.update_queue is not None:
                        state.update_queue.put({
                            "type": "experiment_changes",
                            "desc": desc,
                            "message_id": message_id,
                            "user_id": user_id,
                        })
                    send_telegram_reply(
                        token, chat_id,
                        "Update queued for running pipeline.",
                        reply_to_message_id=message_id,
                    )
                else:
                    state.update_queue = multiprocessing.Queue()
                    pipeline_state = PipelineState.load(workdir)
                    _model = pipeline_state.claude_model if (pipeline_state and pipeline_state.experiment_slug == current_experiment_slug) else "sonnet"
                    state.experiment_model = _model  # Track model used by experiment worker
                    state.experiment_proc = multiprocessing.Process(
                        target=run_experiment_worker,
                        args=(
                            workdir,
                            python_executable,
                            current_experiment_slug,
                            desc,
                            args.experiment_goal,
                            args.profile,
                            args.poll_interval,
                            args.job_timeout,
                            args.max_retries,
                            state.update_queue,
                            token,
                            chat_id,
                            False,  # resume_from_state: new /experiment_changes
                            _model,
                            state.project_config.system_prompt_override,
                            state.project_config.project_id,
                            state.project_config.config,
                        ),
                    )
                    state.experiment_proc.start()
                continue

        # After processing all messages, check if graceful restart conditions are met
        for chat_id, state in project_states.items():
            workdir = state.project_config.workdir
            bot_state = load_bot_state_full(workdir)
            pending_restart = bot_state.get("pending_restart_requests") or []

            if not pending_restart:
                continue

            # Check conditions for graceful restart
            pipeline_state = PipelineState.load(workdir)
            is_pipeline_running = (
                state.experiment_proc is not None
                and state.experiment_proc.is_alive()
            )
            is_pipeline_between_stages = (
                pipeline_state is not None
                and pipeline_state.current_stage is None
                and not pipeline_state.pending_jobs
            )
            alive_q = [e for e in state.q_procs if e[1].is_alive()]
            alive_self = [e for e in state.self_procs if e[1].is_alive()]
            has_running_handlers = bool(alive_q or alive_self)

            # Ready to restart if:
            # - No pipeline running OR pipeline is between stages (state saved)
            # - No /q or /self handlers running
            can_restart = (not is_pipeline_running or is_pipeline_between_stages) and not has_running_handlers

            if can_restart:
                # Clear the pending restart requests
                save_bot_state(workdir, pending_restart_requests=[])

                # Notify the requester(s)
                for req in pending_restart:
                    req_chat_id = req.get("chat_id", chat_id)
                    req_message_id = req.get("message_id")
                    send_telegram_reply(
                        token,
                        req_chat_id,
                        "✅ Restarting now (safe state reached)...",
                        reply_to_message_id=req_message_id,
                    )

                logger.info("Graceful restart: conditions met, exiting with code %s", RESTART_EXIT_CODE)
                sys.exit(RESTART_EXIT_CODE)
