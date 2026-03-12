"""Telegram command dispatch loop — polls for updates and handles 22+ bot commands."""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import time
from datetime import datetime, timezone
from typing import List, Optional

from .base import PipelineContext, PipelineState, list_experiment_plans, setup_logging
from .bot_state import (
    ensure_state_for_slug,
    load_bot_state,
    load_bot_state_full,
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
    send_telegram_reply,
    send_telegram_reply_html,
    send_telegram_reply_markdown,
    set_message_reaction,
)
from .workers import run_experiment_worker, run_q_worker, run_self_worker

logger = logging.getLogger("pipeline")

# Exit code when /restart is requested; run under a supervisor that restarts on this code
RESTART_EXIT_CODE = 77


async def run_telegram_command_loop(
    args,
    workdir: str,
    python_executable: str,
) -> None:
    """Main Telegram polling loop — dispatches all bot commands.

    Called from ``async_main`` when no ``--experiment-changes`` / ``--start-from``
    are given on the CLI (i.e. the bot is in "polling" mode).
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or ""
    chat_id = os.environ.get("TELEGRAM_CHAT_ID") or ""
    admin_user_ids = get_telegram_admin_user_ids()
    if admin_user_ids:
        logger.info("Telegram command whitelist: %s", sorted(admin_user_ids))

    update_queue: Optional[multiprocessing.Queue] = None
    experiment_proc: Optional[multiprocessing.Process] = None
    experiment_model: str = "sonnet"  # Track model used by experiment worker
    # Parallel /q and /self support: list of (req_number, process, query_text, message_id, model)
    q_procs: List[tuple[int, multiprocessing.Process, str, int, str]] = []
    self_procs: List[tuple[int, multiprocessing.Process, str, int, str]] = []
    q_counter = 0  # monotonically increasing request number for /q
    self_counter = 0  # monotonically increasing request number for /self

    current_experiment_slug = load_bot_state(workdir) or args.experiment_slug
    save_bot_state(workdir, current_experiment_slug=current_experiment_slug)
    logger.info("Current experiment: %s", current_experiment_slug)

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
            "Resuming in-progress pipeline on startup: experiment=%s current_stage=%s",
            startup_state.experiment_slug,
            startup_state.current_stage,
        )
        update_queue = multiprocessing.Queue()
        experiment_model = startup_state.claude_model
        experiment_proc = multiprocessing.Process(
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
                update_queue,
                token,
                chat_id,
                True,  # resume_from_state
                experiment_model,
            ),
        )
        experiment_proc.start()
        # Send /status-like message on startup resume
        if token and chat_id:
            status_text = format_status(
                workdir, experiment_proc, experiment_model, q_procs, self_procs, current_experiment_slug, args.profile,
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
            "Clearing stale in-progress state on startup (no experiment changes): experiment=%s",
            startup_state.experiment_slug,
        )
        # Clear the state since there were no changes requested
        startup_state.current_stage = None
        startup_state.current_attempt = 1
        startup_state.pending_jobs = []
        startup_state.save(workdir)

    # Send /status-like message on startup when no pipeline was resumed
    if experiment_proc is None and token and chat_id:
        status_text = format_status(
            workdir, experiment_proc, experiment_model, q_procs, self_procs, current_experiment_slug, args.profile,
        )
        status_text = "\U0001f504 <b>Bot restarted</b>\n\n" + status_text
        send_telegram_reply_html(token, chat_id, status_text)

    # Prime offset so we only process messages sent after pipeline started
    offset, _ = get_updates(token, chat_id, 0, timeout_sec=0)
    cmd_log = CommandLog(workdir)
    poll_timeout = 30
    backup_check_interval_sec = 1 * 60
    next_backup_check_at = time.monotonic() + backup_check_interval_sec
    while True:
        if experiment_proc is not None and not experiment_proc.is_alive():
            experiment_proc.join()
            experiment_proc = None
        # Clean up finished /q processes
        alive_q: List[tuple[int, multiprocessing.Process, str, int, str]] = []
        for entry in q_procs:
            if entry[1].is_alive():
                alive_q.append(entry)
            else:
                entry[1].join()
        q_procs = alive_q
        # Clean up finished /self processes
        alive_self: List[tuple[int, multiprocessing.Process, str, int, str]] = []
        for entry in self_procs:
            if entry[1].is_alive():
                alive_self.append(entry)
            else:
                entry[1].join()
        self_procs = alive_self

        now = time.monotonic()
        if now >= next_backup_check_at:
            state = PipelineState.load(workdir)
            if state is not None and state.experiment_slug == current_experiment_slug and state.s3_backups:
                finished = pop_finished_s3_backups(state)
                if finished:
                    state.save(workdir)
                    for item in finished:
                        send_telegram_reply(
                            token,
                            chat_id,
                            "S3 backup finished.\n"
                            f"pid={item.get('pid', '—')}\n"
                            f"target={item.get('s3_uri', '—')}",
                        )
            next_backup_check_at = time.monotonic() + backup_check_interval_sec

        offset, messages = get_updates(token, chat_id, offset, timeout_sec=poll_timeout)
        for text, message_id, user_id in messages:
            if admin_user_ids and str(user_id) not in admin_user_ids:
                logger.debug("Ignoring message from non-admin user_id=%s", user_id)
                continue

            if parse_help_command(text):
                cmd_log.log_simple_command("/help", text, message_id, user_id)
                send_telegram_reply(
                    token, chat_id, HELP_MESSAGE.strip(),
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
                state = ensure_state_for_slug(workdir, current_experiment_slug)
                state.claude_model = model_choice
                state.save(workdir)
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
                if experiment_proc is not None and experiment_proc.is_alive():
                    experiment_proc.terminate()
                    experiment_proc.join(timeout=10)
                    experiment_proc = None
                state = PipelineState.load(workdir)
                if state is not None:
                    backups = list(state.s3_backups)
                    state.current_stage = None
                    state.current_attempt = 1
                    state.completed_stages = {}
                    state.pending_jobs = []
                    state.experiment_changes = ""
                    state.s3_backups = backups
                    state.save(workdir)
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
                alive_q_procs = [e for e in q_procs if e[1].is_alive()]
                if not alive_q_procs:
                    send_telegram_reply(
                        token, chat_id, "No /q handlers running.",
                        reply_to_message_id=message_id,
                    )
                elif isinstance(kill_q_arg, int):
                    # Kill specific request by number
                    target = [e for e in alive_q_procs if e[0] == kill_q_arg]
                    if target:
                        target[0][1].terminate()
                        target[0][1].join(timeout=10)
                        q_procs = [e for e in q_procs if e[0] != kill_q_arg]
                        send_telegram_reply(
                            token, chat_id, f"Q handler #{kill_q_arg} killed.",
                            reply_to_message_id=message_id,
                        )
                    else:
                        nums = ", ".join(f"#{e[0]}" for e in alive_q_procs)
                        send_telegram_reply(
                            token, chat_id,
                            f"No /q handler #{kill_q_arg}. Running: {nums}",
                            reply_to_message_id=message_id,
                        )
                else:
                    # kill_q_arg == "all"
                    if len(alive_q_procs) > 1:
                        # Require specifying number when multiple running
                        nums = ", ".join(f"#{e[0]}" for e in alive_q_procs)
                        send_telegram_reply(
                            token, chat_id,
                            f"Multiple /q running ({nums}). Specify number: /kill_q N",
                            reply_to_message_id=message_id,
                        )
                    else:
                        alive_q_procs[0][1].terminate()
                        alive_q_procs[0][1].join(timeout=10)
                        q_procs = [e for e in q_procs if e[0] != alive_q_procs[0][0]]
                        send_telegram_reply(
                            token, chat_id, f"Q handler #{alive_q_procs[0][0]} killed.",
                            reply_to_message_id=message_id,
                        )
                continue

            kill_self_arg = parse_kill_self_command(text)
            if kill_self_arg is not None:
                cmd_log.log_simple_command("/kill_self", text, message_id, user_id)
                alive_self_procs = [e for e in self_procs if e[1].is_alive()]
                if not alive_self_procs:
                    send_telegram_reply(
                        token, chat_id, "No /self handlers running.",
                        reply_to_message_id=message_id,
                    )
                elif isinstance(kill_self_arg, int):
                    # Kill specific request by number
                    target = [e for e in alive_self_procs if e[0] == kill_self_arg]
                    if target:
                        target[0][1].terminate()
                        target[0][1].join(timeout=10)
                        self_procs = [e for e in self_procs if e[0] != kill_self_arg]
                        send_telegram_reply(
                            token, chat_id, f"Self handler #{kill_self_arg} killed.",
                            reply_to_message_id=message_id,
                        )
                    else:
                        nums = ", ".join(f"#{e[0]}" for e in alive_self_procs)
                        send_telegram_reply(
                            token, chat_id,
                            f"No /self handler #{kill_self_arg}. Running: {nums}",
                            reply_to_message_id=message_id,
                        )
                else:
                    # kill_self_arg == "all"
                    if len(alive_self_procs) > 1:
                        # Require specifying number when multiple running
                        nums = ", ".join(f"#{e[0]}" for e in alive_self_procs)
                        send_telegram_reply(
                            token, chat_id,
                            f"Multiple /self running ({nums}). Specify number: /kill_self N",
                            reply_to_message_id=message_id,
                        )
                    else:
                        alive_self_procs[0][1].terminate()
                        alive_self_procs[0][1].join(timeout=10)
                        self_procs = [e for e in self_procs if e[0] != alive_self_procs[0][0]]
                        send_telegram_reply(
                            token, chat_id, f"Self handler #{alive_self_procs[0][0]} killed.",
                            reply_to_message_id=message_id,
                        )
                continue

            if parse_status_command(text):
                cmd_log.log_simple_command("/status", text, message_id, user_id)
                status_text = format_status(
                    workdir, experiment_proc, experiment_model, q_procs, self_procs, current_experiment_slug, args.profile,
                )
                send_telegram_reply_html(
                    token, chat_id, status_text,
                    reply_to_message_id=message_id,
                )
                continue

            if parse_restart_command(text):
                cmd_log.log_simple_command("/restart", text, message_id, user_id)
                send_telegram_reply(
                    token,
                    chat_id,
                    "Restarting\u2026 (supervisor will start the bot again).",
                    reply_to_message_id=message_id,
                )
                logger.info("Restart requested via /restart, exiting with code %s", RESTART_EXIT_CODE)
                sys.exit(RESTART_EXIT_CODE)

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
                state = ensure_state_for_slug(workdir, current_experiment_slug)
                running_backups = collect_running_s3_backups(state)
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
                state.s3_backups.append(
                    {
                        "pid": pid,
                        "command": cmd,
                        "s3_uri": s3_uri,
                        "s3_dir": s3_dir,
                        "started_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                state.save(workdir)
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
                state = ensure_state_for_slug(workdir, current_experiment_slug)
                collect_running_s3_backups(state)
                killed, alive = kill_s3_backups(state)
                state.s3_backups = []
                state.save(workdir)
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
                alive_q_procs = [e for e in q_procs if e[1].is_alive()]
                duplicate = next((e for e in alive_q_procs if e[2] == question), None)
                if duplicate:
                    send_telegram_reply(
                        token, chat_id,
                        f"Q handler #{duplicate[0]} is already running with the same query. "
                        "Wait for it to finish or use /kill_q to stop it first.",
                        reply_to_message_id=message_id,
                    )
                    continue
                set_message_reaction(token, chat_id, message_id)
                q_counter += 1
                logger.info("Received /q #%d: %s", q_counter, question[:200])
                _state = PipelineState.load(workdir)
                _model = _state.claude_model if (_state and _state.experiment_slug == current_experiment_slug) else "sonnet"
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
                q_procs.append((q_counter, proc, question, message_id, _model))
                continue

            self_query = parse_self_command(text)
            if self_query is not None:
                # Check for duplicate running self command with same description
                alive_self_procs = [e for e in self_procs if e[1].is_alive()]
                duplicate = next((e for e in alive_self_procs if e[2] == self_query), None)
                if duplicate:
                    send_telegram_reply(
                        token, chat_id,
                        f"Self handler #{duplicate[0]} is already running with the same query. "
                        "Wait for it to finish or use /kill_self to stop it first.",
                        reply_to_message_id=message_id,
                    )
                    continue
                set_message_reaction(token, chat_id, message_id)
                self_counter += 1
                logger.info("Received /self #%d: %s", self_counter, self_query[:200])
                _state = PipelineState.load(workdir)
                _model = _state.claude_model if (_state and _state.experiment_slug == current_experiment_slug) else "sonnet"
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
                self_procs.append((self_counter, proc, self_query, message_id, _model))
                continue

            desc = parse_experiment_changes_command(text)
            if desc is not None:
                cmd_log.log_simple_command("/experiment_changes", text, message_id, user_id)
                set_message_reaction(token, chat_id, message_id)
                logger.info("Received /experiment_changes: %s", desc[:200])
                if experiment_proc is not None and experiment_proc.is_alive():
                    if update_queue is not None:
                        update_queue.put({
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
                    update_queue = multiprocessing.Queue()
                    _state = PipelineState.load(workdir)
                    _model = _state.claude_model if (_state and _state.experiment_slug == current_experiment_slug) else "sonnet"
                    experiment_model = _model  # Track model used by experiment worker
                    experiment_proc = multiprocessing.Process(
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
                            update_queue,
                            token,
                            chat_id,
                            False,  # resume_from_state: new /experiment_changes
                            _model,
                        ),
                    )
                    experiment_proc.start()
                continue
