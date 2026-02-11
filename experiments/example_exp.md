# <experiment_name>

## Hypothesis / goal

<Short description of what is being tested and why. E.g. Finetune on FineWeb to improve reasoning; compare 1B vs 3B baselines.>

---

## Setup

- **Base model(s):** <e.g. from BASELINE_MODELS or custom checkpoint>
- **Training config:**
  - `total_batch_size`: —
  - `gradient_accumulation_steps`: —
  - `limit_dataset_items`: —
  - `num_gpus`: —
  - `instance_type`: —
  - (other args from `run_training.py` experiment_config as needed)
- **Artifact paths:** `artifacts/experiments/<experiment_name>/<model_name>/checkpoint-<step>/`

---

## Results

<!-- BEGIN GENERATED TABLES: replace this block with output of script that reads artifacts/experiments/.../evaluation/*.json -->

| checkpoint | arc | hellaswag | mmlu_pro |
| ---------- | --- | --------- | -------- |
| <model_name>/checkpoint-<step> | — | — | — |

<!-- END GENERATED TABLES -->

---

## Conclusions

<Short takeaway: whether the hypothesis was supported, what to try next, or pointer to follow-up experiments.>

---

## Changelog / notes

- <YYYY-MM-DD> <e.g. Eval run, Job failed re-ran with --force>
