Goal

A single research loop process handles N projects in parallel, where:
- Each project has its own Telegram chat
- Each project has its own config (workdir, paths, scripts)
- Projects share similar structure (artifacts layout, training/eval script interface)
- The research loop code itself remains in one place

➡️ Architecture Design

➡️ Core Concept: ProjectConfig

Introduce a project registry — a YAML/JSON file that defines all projects the loop manages. Each project is fully self-contained with its own workdir, Telegram chat, and config overrides.

```yaml
➡️ projects.yaml (or projects.json)
projects:
  embeds_optim:
    workdir: /workspace-SR004.nfs2/d.tarasov/arkhip/run/projects/llm_embeds_optim
    telegram_chat_id: "123456789"
    telegram_bot_token: ${TELEGRAM_BOT_TOKEN}   # can share token, different chat
    config:
      project_slug: embeds_optim
      mls_bin: /home/jovyan/.mlspace/envs/embeds_optim/bin/mls
      # ... any ResearchLoopConfig overrides
    agent:
      system_prompt_file: null  # use default template
      # or custom: system_prompt_file: /path/to/custom_system_prompt.md

  new_project:
    workdir: /workspace-SR004.nfs2/d.tarasov/arkhip/run/projects/new_project
    telegram_chat_id: "987654321"
    telegram_bot_token: ${TELEGRAM_BOT_TOKEN_2}  # can be different bot
    config:
      project_slug: new_project
      mls_bin: /home/jovyan/.mlspace/envs/new_project/bin/mls
```


➡️ Phase 1: Introduce ProjectConfig and project registry (foundation)

Files to modify: new file project_config.py, modify config.py

1. Create scripts/research_loop/project_config.py:
   - Define ProjectConfig dataclass:
     ```python
     @dataclass
     class ProjectConfig:
         project_id: str            # unique key, e.g. "embeds_optim"
         workdir: str               # absolute path to project root
         telegram_bot_token: str
         telegram_chat_id: str
         python_executable: str     # default: sys.executable
         config: ResearchLoopConfig # project-specific RL config
         system_prompt_override: Optional[str] = None
     ```
   - Define ProjectRegistry class:
     - load(path: str) -> ProjectRegistry — parse projects.yaml
     - get(project_id: str) -> ProjectConfig
     - list_projects() -> List[str]
     - Supports env var interpolation in YAML values (${VAR})

2. Modify config.py:
   - ResearchLoopConfig.from_env() stays as-is (backward compat)
   - Add ResearchLoopConfig.from_dict(overrides: dict) factory — creates config from a dict of overrides (for per-project config from YAML)
   - Remove module-level singleton reliance; config now comes from ProjectConfig

➡️ Phase 2: Make state files project-scoped (isolation)

Files to modify: base.py, bot_state.py

3. Modify PipelineState to be project-aware:
   - Change STATE_FILENAME and RUN_HISTORY_FILENAME from class constants to be parameterized by project_id:
     ```python
     # Before: "artifacts/research_loop_state.json"
     # After:  "artifacts/projects/{project_id}/research_loop_state.json"
     ```
   - All save(), load(), clear() methods already take workdir — no signature change needed, but the path computation changes
   - Backward compatibility: If no project_id is set, fall back to old paths
   - Alternatively (simpler): since each project has its own workdir, the existing paths (artifacts/research_loop_state.json relative to workdir) already provide isolation. If each project has a distinct workdir, no path changes are needed.

4. Modify bot_state.py:
   - Same logic: bot state is relative to workdir, so if workdirs differ, state is already isolated
   - If projects can share a workdir (unlikely but possible), namespace the filename by project_id

> Decision point: If every project has a unique workdir (recommended), Phase 2 is essentially free — existing relative paths already isolate projects. We just need to make sure the command loop passes the right workdir for each project.

➡️ Phase 3: Multi-chat Telegram command loop (dispatcher)

Files to modify: commands.py, telegram_notify.py

5. Modify Telegram polling to handle multiple chats:

   Option A (recommended): Single bot, multiple chats
   - One bot token, bot is added to N different Telegram group chats
   - get_updates() already returns chat_id per message — just need to route
   - Modify the command loop to maintain per-project state:
     ```python
     # Instead of one experiment_proc, one set of q_procs, etc.:
     project_states: Dict[str, ProjectCommandState] = {}
     
     @dataclass
     class ProjectCommandState:
         project_config: ProjectConfig
         experiment_proc: Optional[Process]
         update_queue: Optional[Queue]
         q_procs: List[...]
         self_procs: List[...]
         current_experiment_slug: str
         # ...
     ```
   - On each incoming message, look up chat_id → project_config → route to the right project state
   - Messages from unknown chats are ignored (or logged)

   Option B: Multiple bot tokens
   - Each project has its own bot token → run one polling loop per bot
   - Use asyncio.gather() to poll all bots concurrently in one process
   - Slightly cleaner isolation but more Telegram bots to manage

   Recommendation: Start with Option A (single bot, multi-chat). It's simpler and most practical. Support Option B as a future enhancement.

6. Modify telegram_notify.py:
   - All send_* functions already accept token and chat_id as parameters — they're already project-agnostic ✓
   - No structural changes needed, just ensure the right (token, chat_id) pair is passed through for each project

➡️ Phase 4: Multi-project worker management (parallelism)

Files to modify: commands.py, workers.py

7. Per-project experiment workers:
   - Currently: experiment_proc is a single Process variable
   - Change to: Dict[str, Process] keyed by project_id
   - Each project can have at most one running experiment pipeline
   - /kill in a chat only kills that project's experiment worker
   - /status in a chat only shows that project's status

8. Per-project /q and /self workers:
   - Currently: flat lists q_procs, self_procs
   - Change to: Dict[str, List[...]] keyed by project_id
   - Each /q or /self command runs in the context of its project's workdir

9. Modify run_experiment_worker:
   - Already receives workdir, token, chat_id as params — already project-scoped ✓
   - Add project_config: ProjectConfig (or its serializable fields) to pass project-specific config
   - The worker sets config on the PipelineContext from ProjectConfig.config instead of using the global singleton

➡️ Phase 5: Project-aware PipelineContext and Agent (context injection)

Files to modify: base.py, agent.py

10. Modify PipelineContext:
    - Add project_id: str field
    - The config field is already present — just ensure it's populated from ProjectConfig.config rather than the global singleton
    - Remove/deprecate the lazy get_config() import in __init__

11. Modify AgentHelper:
    - The system prompt (SYSTEM_PROMPT) is currently hardcoded with project-specific paths
    - Make it a template that gets populated from ProjectConfig:
      ```python
      SYSTEM_PROMPT_TEMPLATE = """\
      You are a research engineer assistant working on an ML experiments project.
      
      ## Project layout
      - Current working directory: {workdir}
      - Source code: {source_code_dir} (models, trainer, data, constants)
      - Training jobs script: {training_script} — defines experiment_configs, launches MLS jobs
      - Evaluation script: {eval_script} — launches evaluation jobs
      ...
      """
      ```
    - ProjectConfig provides the template variables, or the user can supply a full system_prompt_override
    - For projects with identical structure, the template with just workdir substitution is enough

➡️ Phase 6: Entry point and CLI changes

Files to modify: __main__.py, cli.py

12. Modify CLI:
    - Add --projects-file argument (default: projects.yaml next to the script, or env RL_PROJECTS_FILE)
    - Add --project argument to select a single project (for CLI-mode single runs)
    - In Telegram polling mode: load all projects from the file and run multi-project command loop
    - In CLI pipeline mode: --project selects which project config to use

13. Modify __main__.py:
    - Load ProjectRegistry from --projects-file
    - For Telegram mode: pass registry to run_telegram_command_loop()
    - For CLI mode: resolve single project, create context, run pipeline as before

➡️ Phase 7: Backward compatibility and migration

14. Backward compatibility mode (no projects.yaml):
    - If --projects-file is not provided and no projects.yaml exists:
      - Fall back to current behavior (single project from env vars)
      - Auto-create a virtual ProjectConfig from TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, os.getcwd(), and get_config()
    - This ensures zero breaking changes for current usage

15. Migration helper:
    - Add a command or script: python -m scripts.research_loop --generate-projects-config
    - Generates a projects.yaml from current env vars as a starting point