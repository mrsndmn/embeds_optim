# Plan experiment

You accept an **experiment description** from the user and produce an **experiment plan** that is saved under the template-llms project.

## Input

- **Experiment description**: free-form text describing what to run (e.g. "Run simple training for all baseline models on 128 training samples. Run training with the same global batch size of 32 for 4 steps.").

## Steps

1. **Generate experiment slug**
   - Short, lowercase, hyphenated identifier (e.g. `baseline-128samples-bs32-4steps`).
   - Use it as the experiment name and in the output file path.

2. **Analyze required changes**
   - **Model/tokenizer code** (`template-llms/src/my/models/`): decide if the experiment needs changes to modeling, configuration, or tokenization (e.g. new architecture, different tokenizer, LoRA/adapters). If none, state "No model/tokenizer changes."
   - **Trainer code** (`template-llms/src/my/trainer/trainer.py`, `arguments.py`, etc.): decide if the experiment needs changes to training loop, logging, custom args, or loss. If none, state "No trainer changes."

3. **Define jobs**
   - List each training job: which model(s) from `BASELINE_MODELS` (see `template-llms/src/my/constants.py`) or custom checkpoints, and the exact training config.
   - For each job specify:
     - **num_gpus**: number of GPUs (e.g. 1, 2, 4).
     - **instance_type**: e.g. `a100.1gpu`, `a100.2gpu`.
     - **total_batch_size**, **gradient_accumulation_steps**, **limit_dataset_items**, **max_steps** (or **num_train_epochs**) and any other args that define the run.
   - Ensure `total_batch_size = per_device_train_batch_size * num_gpus * gradient_accumulation_steps`.
   - Recommended per_device_train_batch_size for models sizes: 1B -> batch_size=4, 3B -> batch_size=2
   - Recommended total_batch_size for full finetuning experiments is 128

4. **Write the plan file**
   - **Path**: `template-llms/experiments/{experiment_slug}.md`
   - **Format**: Follow `template-llms/experiments/example_exp.md`:
     - Title: `# <experiment_name>` (use experiment slug or human-readable name).
     - **Hypothesis / goal**: short summary of what is being tested.
     - **Setup**:
       - Base model(s).
       - Training config (total_batch_size, gradient_accumulation_steps, limit_dataset_items, num_gpus, instance_type, steps/epochs, etc.).
       - Artifact paths.
     - **Code changes** (new section):
       - **Model/tokenizer files to modify**: list paths under `template-llms/src/my/models/` or "None."
       - **Trainer files to modify**: list paths under `template-llms/src/my/trainer/` or "None."
     - **Jobs** (new section):
       - Table or list: one row per job with description, num_gpus, instance_type, and main config (batch size, steps, dataset size).
     - **Results**: placeholder table (checkpoint | arc | hellaswag | mmlu_pro) as in example_exp.md.
     - **Conclusions** and **Changelog / notes** placeholders.

5. **Implementability**
   - The plan must be concrete enough to implement in `template-llms/scripts/jobs/run_training.py` (experiment_configs, hashing, output_dir under `artifacts/experiments_in_progress/` then `artifacts/experiments/`) and to run evaluation via `template-llms/scripts/jobs/run_evaluation.py`.

## Context to respect

- `template-llms/.cursor/rules/overview.mdc`: jobs in `run_training.py`, evaluation in `run_evaluation.py`, BASELINE_MODELS, 1-GPU dev but multi-GPU jobs.
- `template-llms/.cursor/rules/artifacts-structure.mdc`: artifact paths and evaluation layout.
- Baseline models: `template-llms/src/my/constants.py` → `BASELINE_MODELS`.

## Output

- Create or overwrite `template-llms/experiments/{experiment_slug}.md` with the full plan.
- Reply with the experiment slug and a short summary of the plan (what changes, how many jobs, GPUs per job).
