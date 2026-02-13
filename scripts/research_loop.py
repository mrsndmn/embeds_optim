#!/usr/bin/env python3
"""
Research pipeline with human-in-the-loop using Claude Agent SDK.

Pipeline steps:
1) Build Experiment Plan (consider project overview, experiments/*.md, run_training.py)
2) User approves plan or provides modifications
3) Commit plan and push
4) Implement code for plan, write and run tests
5) Create merge request and get user approval to merge
6) Run training jobs (with user approval)
7) Track job status; fetch logs and debug if failed; on success run evaluation
8) Track evaluation jobs; debug if failed; optionally rerun training (user approval)
9) When evaluation finished: run results.py, analyze, send to user, propose next steps

Run from project root:
  PYTHONPATH=./src python scripts/research_loop.py

Requires: pip install claude-agent-sdk
"""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Project root (parent of scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from claude_agent_sdk import (
        ClaudeAgentOptions,
        ClaudeSDKClient,
        create_sdk_mcp_server,
        tool,
    )
except ImportError:
    print("Install claude-agent-sdk: pip install claude-agent-sdk", file=sys.stderr)
    sys.exit(1)

try:
    from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile
    HAS_MLS = True
except ImportError:
    HAS_MLS = False


def _run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    capture: bool = True,
) -> tuple[int, str, str]:
    """Run command; return (returncode, stdout, stderr)."""
    cwd = cwd or PROJECT_ROOT
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    r = subprocess.run(
        cmd,
        cwd=cwd,
        env=full_env,
        capture_output=capture,
        text=True,
    )
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    return r.returncode, out, err


def _blocking_input(prompt: str, options: list[str]) -> str:
    """Synchronous user input; run from executor in async context."""
    opts_str = " / ".join(options)
    while True:
        reply = input(f"{prompt} [{opts_str}]: ").strip().lower()
        for o in options:
            if o.lower() == reply or (len(reply) == 1 and o.lower().startswith(reply)):
                return o
        print(f"Choose one of: {options}")


def _wait_for_jobs_sync(
    poll_interval_sec: int = 60,
    timeout_sec: int = 7200,
) -> str:
    """
    Long-running polling loop (plain Python, no agent). Run in executor from async tool.
    Polls get_in_progress_jobs until empty or timeout. Prints progress to stderr.
    Returns summary string for the agent.
    """
    if not HAS_MLS:
        return "mls not available; cannot wait for jobs."
    start = time.monotonic()
    last_count = -1
    last_job_ids: list[str] = []
    while (time.monotonic() - start) < timeout_sec:
        try:
            jobs = get_in_progress_jobs()
        except Exception as e:
            return f"Error polling jobs: {e}"
        n = len(jobs)
        job_ids = [str(j.get("job_id", j.get("id", ""))) for j in jobs if j.get("job_id") or j.get("id")]
        if n != last_count or job_ids != last_job_ids:
            descs = [j.get("job_desc", "?")[:60] for j in jobs[:3]]
            print(f"[wait_for_jobs] {n} in progress (poll every {poll_interval_sec}s, timeout {timeout_sec}s)" + (
                f": {descs}" if descs else ""
            ), file=sys.stderr)
            last_count = n
            last_job_ids = job_ids
        if n == 0:
            elapsed = int(time.monotonic() - start)
            return f"All jobs finished. (waited {elapsed}s)"
        time.sleep(poll_interval_sec)
    # Timeout
    try:
        jobs = get_in_progress_jobs()
    except Exception:
        jobs = []
    job_ids = [str(j.get("job_id", j.get("id", ""))) for j in jobs if j.get("job_id") or j.get("id")]
    return (
        f"Timeout after {timeout_sec}s. {len(jobs)} job(s) still in progress. "
        f"job_ids for logs: {job_ids}. Use get_job_logs with each id once they are no longer in progress."
    )


# --- MCP tools for the research pipeline ---


@tool(
    "request_human_approval",
    "Request approval or choice from the user. Use for: approving experiment plan, approving merge, approving training run. Blocks until user responds.",
    {"message": str, "options": list},
)
async def request_human_approval(args: dict[str, Any]) -> dict[str, Any]:
    """Ask user for approval; options e.g. ['yes', 'no'] or ['approve', 'edit', 'reject']."""
    message = args.get("message", "Approve?")
    options = args.get("options", ["yes", "no"])
    if not options:
        options = ["yes", "no"]
    loop = asyncio.get_event_loop()
    choice = await loop.run_in_executor(
        None,
        lambda: _blocking_input(message, options),
    )
    return {"content": [{"type": "text", "text": f"User chose: {choice}"}]}


@tool(
    "git_commit_and_push",
    "Commit and push changes. Use after user approved the plan or after implementing code.",
    {"message": str, "paths": list},
)
async def git_commit_and_push(args: dict[str, Any]) -> dict[str, Any]:
    """Run git add, commit, push from project root."""
    message = args.get("message", "Update")
    paths = args.get("paths")  # optional list of paths to add; if None, add all
    root = PROJECT_ROOT
    if paths:
        for p in paths:
            code, out, err = _run_cmd(["git", "add", p], cwd=root)
            if code != 0:
                return {"content": [{"type": "text", "text": f"git add failed: {err}"}], "is_error": True}
    else:
        code, out, err = _run_cmd(["git", "add", "-A"], cwd=root)
        if code != 0:
            return {"content": [{"type": "text", "text": f"git add -A failed: {err}"}], "is_error": True}
    code, out, err = _run_cmd(["git", "commit", "-m", message], cwd=root)
    if code != 0:
        if "nothing to commit" in (out + err).lower():
            return {"content": [{"type": "text", "text": "Nothing to commit (working tree clean)."}]}
        return {"content": [{"type": "text", "text": f"git commit failed: {out} {err}"}], "is_error": True}
    code, out, err = _run_cmd(["git", "push"], cwd=root)
    if code != 0:
        return {"content": [{"type": "text", "text": f"git push failed: {out} {err}"}], "is_error": True}
    return {"content": [{"type": "text", "text": f"Committed and pushed: {message}"}]}


@tool(
    "run_training_jobs",
    "Run training jobs (scripts/jobs/run_training.py). Idempotent: skips jobs already run or in progress. Ask user approval before calling with dry=false.",
    {"dry": bool},
)
async def run_training_jobs(args: dict[str, Any]) -> dict[str, Any]:
    """Launch training jobs; dry=True only prints, dry=False actually launches."""
    dry = args.get("dry", True)
    cmd = [sys.executable, "scripts/jobs/run_training.py"]
    if dry:
        cmd.append("--dry")
    env = {"PYTHONPATH": str(PROJECT_ROOT / "src")}
    code, out, err = _run_cmd(cmd, cwd=PROJECT_ROOT, env=env)
    text = out + ("\n" + err if err else "")
    if code != 0:
        return {"content": [{"type": "text", "text": text}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "run_evaluation_jobs",
    "Run evaluation jobs (scripts/jobs/run_evaluation.py). Evaluates all checkpoints. Use after training jobs completed successfully.",
    {"dry": bool, "benchmark_group": str},
)
async def run_evaluation_jobs(args: dict[str, Any]) -> dict[str, Any]:
    """Launch evaluation jobs."""
    dry = args.get("dry", True)
    benchmark_group = args.get("benchmark_group", "all")
    cmd = [sys.executable, "scripts/jobs/run_evaluation.py", "--benchmark_group", benchmark_group]
    if dry:
        cmd.append("--dry")
    env = {"PYTHONPATH": str(PROJECT_ROOT / "src")}
    code, out, err = _run_cmd(cmd, cwd=PROJECT_ROOT, env=env)
    text = out + ("\n" + err if err else "")
    if code != 0:
        return {"content": [{"type": "text", "text": text}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "wait_for_jobs_to_finish",
    "Long-running: run a polling loop until no jobs are in progress (or timeout). Use this instead of repeatedly calling get_in_progress_jobs. One call blocks until jobs finish or timeout_sec; progress is printed to stderr. Use after run_training_jobs or run_evaluation_jobs.",
    {"poll_interval_sec": int, "timeout_sec": int},
)
async def wait_for_jobs_to_finish_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Run blocking wait loop in executor; return summary to agent."""
    poll = max(30, args.get("poll_interval_sec", 60))
    timeout = max(60, args.get("timeout_sec", 7200))
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: _wait_for_jobs_sync(poll_interval_sec=poll, timeout_sec=timeout),
    )
    return {"content": [{"type": "text", "text": result}]}


@tool(
    "get_in_progress_jobs",
    "Get list of training/evaluation jobs currently in progress (queue or running). Use for a quick check; for waiting until done use wait_for_jobs_to_finish instead.",
    {},
)
async def get_in_progress_jobs_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Return summary of in-progress jobs from mls."""
    if not HAS_MLS:
        return {"content": [{"type": "text", "text": "mls.manager.job.utils not available; cannot list jobs."}]}
    try:
        jobs = get_in_progress_jobs()
        lines = [j.get("job_desc", str(j)) for j in jobs]
        text = "\n".join(lines) if lines else "No jobs in progress."
        return {"content": [{"type": "text", "text": text}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": str(e)}], "is_error": True}


@tool(
    "get_job_logs",
    "Fetch logs for a job by id. Run: mls job logs <job_id>. Use ONLY for jobs that are NOT in progress (stopped, failed, or completed). For in-progress jobs this may block/stuck.",
    {"job_id": str},
)
async def get_job_logs_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Run mls job logs <job_id> and return stdout+stderr."""
    job_id = args.get("job_id", "").strip()
    if not job_id:
        return {"content": [{"type": "text", "text": "job_id is required"}], "is_error": True}
    code, out, err = _run_cmd(["mls", "job", "logs", job_id], cwd=PROJECT_ROOT)
    text = out + ("\n" + err if err else "")
    if code != 0:
        return {"content": [{"type": "text", "text": text}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "run_results_script",
    "Run scripts/results.py to aggregate evaluation results (last checkpoint per experiment) and print a table. Use after evaluation jobs finished.",
    {"experiment_group": list, "model": str, "tablefmt": str},
)
async def run_results_script_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Run results.py with optional filters."""
    cmd = [sys.executable, "scripts/results.py"]
    if args.get("tablefmt"):
        cmd.extend(["--tablefmt", args["tablefmt"]])
    if args.get("experiment_group"):
        cmd.extend(["--experiment_group"] + list(args["experiment_group"]))
    if args.get("model"):
        cmd.extend(["--model", args["model"]])
    env = {"PYTHONPATH": str(PROJECT_ROOT / "src")}
    code, out, err = _run_cmd(cmd, cwd=PROJECT_ROOT, env=env)
    text = out + ("\n" + err if err else "")
    if code != 0:
        return {"content": [{"type": "text", "text": text}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "run_tests",
    "Run tests (pytest). Use after implementing or changing code.",
    {"verbose": bool},
)
async def run_tests_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Run pytest in project root."""
    cmd = [sys.executable, "-m", "pytest", "tests/", "-v"]
    if not args.get("verbose", True):
        cmd = [sys.executable, "-m", "pytest", "tests/"]
    code, out, err = _run_cmd(cmd, cwd=PROJECT_ROOT)
    text = out + ("\n" + err if err else "")
    if code != 0:
        return {"content": [{"type": "text", "text": text}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "push_branch_and_mr_info",
    "Push current branch to origin and return instructions/URL for creating a merge request. User will create and approve MR in GitLab.",
    {"branch_name": str, "title": str, "description": str},
)
async def push_branch_and_mr_info(args: dict[str, Any]) -> dict[str, Any]:
    """Push branch and return MR creation hint."""
    branch_name = args.get("branch_name", "")
    title = args.get("title", "Research pipeline changes")
    description = args.get("description", "")
    root = PROJECT_ROOT
    if not branch_name:
        code, out, err = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
        branch_name = out.strip() if code == 0 else "research-branch"
    code, out, err = _run_cmd(["git", "push", "-u", "origin", branch_name], cwd=root)
    if code != 0:
        return {"content": [{"type": "text", "text": f"git push failed: {out} {err}"}], "is_error": True}
    code, out, err = _run_cmd(["git", "remote", "get-url", "origin"], cwd=root)
    remote = out.strip() if code == 0 else "origin"
    # GitLab: project URL often like https://gitlab.2a2i.org/group/project -> MR create is .../project/-/merge_requests/new?merge_request[source_branch]=...
    base = remote.replace(".git", "").rstrip("/")
    mr_url = f"{base}/-/merge_requests/new?merge_request[source_branch]={branch_name}"
    text = (
        f"Branch pushed: {branch_name}\n"
        f"Create merge request: {mr_url}\n"
        f"Title: {title}\n"
        f"Description: {description}\n"
        "Ask user to create the MR and merge after review."
    )
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "read_file",
    "Read contents of a file in the project (path relative to project root).",
    {"path": str},
)
async def read_file_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Read file from project."""
    path = args.get("path", "")
    if not path or ".." in path:
        return {"content": [{"type": "text", "text": "Invalid path"}], "is_error": True}
    full = PROJECT_ROOT / path
    if not full.is_file():
        return {"content": [{"type": "text", "text": f"File not found: {path}"}], "is_error": True}
    try:
        content = full.read_text(encoding="utf-8", errors="replace")
        return {"content": [{"type": "text", "text": content}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": str(e)}], "is_error": True}


@tool(
    "list_experiments_and_artifacts",
    "List experiment groups and artifact paths: experiments/ dir and artifacts/experiments/ structure.",
    {},
)
async def list_experiments_and_artifacts_tool(args: dict[str, Any]) -> dict[str, Any]:
    """List experiments dir and artifacts/experiments subdirs."""
    lines = []
    exp_dir = PROJECT_ROOT / "experiments"
    if exp_dir.is_dir():
        lines.append("experiments/: " + ", ".join(p.name for p in exp_dir.iterdir() if p.is_file() and p.suffix == ".md"))
    art = PROJECT_ROOT / "artifacts" / "experiments"
    if art.is_dir():
        lines.append("artifacts/experiments/: " + ", ".join(p.name for p in art.iterdir() if p.is_dir()))
    else:
        lines.append("artifacts/experiments/ not found or empty")
    return {"content": [{"type": "text", "text": "\n".join(lines)}]}


@tool(
    "read_log_tail",
    "Read last N lines from a log file under project (e.g. artifacts/.../logs/*.log). Use for debugging failed jobs when logs are available locally.",
    {"path": str, "lines": int},
)
async def read_log_tail_tool(args: dict[str, Any]) -> dict[str, Any]:
    """Read tail of a log file."""
    path = args.get("path", "")
    n = args.get("lines", 100)
    if not path or ".." in path:
        return {"content": [{"type": "text", "text": "Invalid path"}], "is_error": True}
    full = PROJECT_ROOT / path
    if not full.is_file():
        return {"content": [{"type": "text", "text": f"File not found: {path}"}], "is_error": True}
    try:
        with open(full, encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
        tail = "".join(all_lines[-n:]) if len(all_lines) > n else "".join(all_lines)
        return {"content": [{"type": "text", "text": tail}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": str(e)}], "is_error": True}


def _build_system_prompt() -> str:
    return """You are a research assistant for the embeds_optim project. Your role is to run a **research pipeline with human-in-the-loop** in strict order.

## Project context
- Goal: new optimization method for embeddings layer in transformers models (based on transformers 5.1.0).
- Experiments are defined in code in scripts/jobs/run_training.py; evaluation in scripts/jobs/run_evaluation.py.
- Results: scripts/results.py aggregates last checkpoint per experiment from artifacts/experiments/ and prints a table.
- Artifacts layout: artifacts/experiments/<experiment_name>/<model_name>/checkpoint-<step>/evaluation/<benchmark>.json
- Use the tools to read .cursor/rules/overview.mdc, .cursor/rules/artifacts-structure.mdc, and experiments/*.md when building the plan.

## Pipeline (follow this order)

1) **Build Experiment Plan**
   - Read project overview, artifacts structure, and any experiments/*.md.
   - Read scripts/jobs/run_training.py to see how experiments are defined.
   - Produce a concrete experiment plan: hypothesis, code changes (which files), training config (experiment_group, instance_type, max_steps, etc.), and expected artifacts. Write the plan clearly for the user.

2) **Approve plan**
   - Call request_human_approval with the plan summary and options like ["approve", "edit", "reject"].
   - If user says "edit", ask what to change and revise the plan, then request approval again until approved or rejected.

3) **Commit and push the plan**
   - Save the plan to a file (e.g. experiments/<name>.md) if not already there, then call git_commit_and_push with message describing the plan.

4) **Implement code and tests**
   - Implement the code changes described in the plan (modify model/trainer files, add experiment in run_training.py as needed).
   - Write or extend tests (tests/) and run run_tests. Fix any failures. Repeat until tests pass.

5) **Merge request**
   - Call push_branch_and_mr_info with branch name, title and description. Then call request_human_approval to ask the user to create the MR in GitLab and merge it (options e.g. ["merged", "not_merged"]).

6) **Run training jobs**
   - Call request_human_approval to confirm launching training jobs (options ["yes", "no"]).
   - If yes: call run_training_jobs with dry=false. If no: stop or ask what to do next.

7) **Track training jobs**
   - Call wait_for_jobs_to_finish once (with poll_interval_sec e.g. 60, timeout_sec e.g. 7200). This runs a long-running polling loop in plain code; the agent gets one result when done. Do NOT repeatedly call get_in_progress_jobs. If jobs failed after wait: use get_job_logs with the job_id (only when the job is no longer in progress) to fetch logs, analyze and suggest fixes; optionally suggest code changes and re-run after user approval.
   - When training jobs have finished successfully (artifacts in artifacts/experiments/...), run evaluation: call run_evaluation_jobs with dry=false and appropriate benchmark_group.

8) **Track evaluation jobs**
   - Call wait_for_jobs_to_finish once (same as above). When done, if evaluation failed use get_job_logs with the job_id (only when the job is no longer in progress) to fetch logs and debug; suggest fixes. If user wants to rerun training, go back to step 6 with approval.

9) **Results and next steps**
   - When evaluation is done, call run_results_script with experiment_group and tablefmt "simple" to get the results table.
   - Analyze the results and present them to the user. Propose further experiments or a new hypothesis (e.g. scale up, change hyperparams, new ablation).

Always use the tools for file reads, git, jobs, and user approval; do not assume state. When asking for approval, be concise and show the relevant summary.
"""


def _allowed_tools() -> list[str]:
    prefix = "mcp__research__"
    return [
        f"{prefix}request_human_approval",
        f"{prefix}git_commit_and_push",
        f"{prefix}run_training_jobs",
        f"{prefix}run_evaluation_jobs",
        f"{prefix}wait_for_jobs_to_finish",
        f"{prefix}get_in_progress_jobs",
        f"{prefix}get_job_logs",
        f"{prefix}run_results_script",
        f"{prefix}run_tests",
        f"{prefix}push_branch_and_mr_info",
        f"{prefix}read_file",
        f"{prefix}list_experiments_and_artifacts",
        f"{prefix}read_log_tail",
    ]


async def run_pipeline() -> None:
    """Run the research pipeline with Claude and MCP tools."""
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"allowed_tools: {len(_allowed_tools())}")
    print(f"system_prompt length: {len(_build_system_prompt())}")
    server = create_sdk_mcp_server(
        name="research",
        version="1.0.0",
        tools=[
            request_human_approval,
            git_commit_and_push,
            run_training_jobs,
            run_evaluation_jobs,
            wait_for_jobs_to_finish_tool,
            get_in_progress_jobs_tool,
            get_job_logs_tool,
            run_results_script_tool,
            run_tests_tool,
            push_branch_and_mr_info,
            read_file_tool,
            list_experiments_and_artifacts_tool,
            read_log_tail_tool,
        ],
    )

    options = ClaudeAgentOptions(
        cwd=PROJECT_ROOT,
        mcp_servers={"research": server},
        allowed_tools=_allowed_tools(),
        system_prompt=_build_system_prompt(),
    )

    initial_prompt = """Start the research pipeline. First build an experiment plan based on the project overview and existing experiments (read .cursor/rules/overview.mdc, .cursor/rules/artifacts-structure.mdc, experiments/*.md, and scripts/jobs/run_training.py). Then follow the pipeline steps: approve with user, commit, implement code and tests, MR, training, evaluation, results and next steps. Proceed step by step and use the tools for every action."""

    from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock

    async with ClaudeSDKClient(options=options) as client:
        await client.query(initial_prompt)

        async for message in client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        print(block.text)
                    elif isinstance(block, ToolUseBlock):
                        print(f"[Tool: {block.name}]")


def main() -> None:
    os.chdir(PROJECT_ROOT)
    asyncio.run(run_pipeline())


if __name__ == "__main__":
    main()
