# Russian Vocabulary Adaptation

## Hypothesis

Adapt pretrained Llama 3.2 1B to Russian by extending tokenizer vocabulary and training only embedding-related components on Russian text (`fineweb_edu_translated_ru`), while keeping the backbone frozen.

---

## Setup

- **Base model(s):**
  - `artifacts/experiments/original_models/Llama-3.2-ru-giga-1B`
  - `artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B`
- **Default num_gpus:** 4
- **Instance type:** `a100.4gpu`
- **Artifact path:** `artifacts/experiments/ru-vocab/`
- **Training function:** `ru_vocab_experiments()` in `scripts/jobs/run_training.py`

---

## Results

<!-- BEGIN GENERATED TABLES: replace this block with output of script that reads artifacts/experiments/.../evaluation/*.json -->

### Russian vocabulary adaptation results — Llama 1B (Jobs 45–48)

| experiment | model | tokenizer | dataset | optimized_params | low_dim | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | arc_ru | hellaswag_ru |
| ---------- | ----- | --------- | ------- | ---------------- | ------- | -------- | --- | ----- | --------- | ---- | -------- | ---------- | ------ | ------------ |
| ru-vocab | Llama-3.2-ru-giga-1B | ru-giga | fineweb_edu_translated_ru | embeddings_lm_head | — | 4 | — | — | — | — | — | — | — | — |
| ru-vocab | Llama-3.2-ru-tpro-1B | ru-tpro | fineweb_edu_translated_ru | embeddings_lm_head | — | 4 | — | — | — | — | — | — | — | — |
| ru-vocab | Llama-3.2-ru-giga-1B | ru-giga | fineweb_edu_translated_ru | embeddings_linear_projection_pretrained_lm_head | 2048 | 4 | — | — | — | — | — | — | — | — |
| ru-vocab | Llama-3.2-ru-tpro-1B | ru-tpro | fineweb_edu_translated_ru | embeddings_linear_projection_pretrained_lm_head | 2048 | 4 | — | — | — | — | — | — | — | — |

**Baseline (for comparison):**
| experiment | model | tokenizer | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa |
| ---------- | ----- | --------- | --- | ----- | --------- | ---- | -------- | ---------- |
| original_models | Llama-3.2-1B | original | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 |

<!-- END GENERATED TABLES -->

---

## Conclusions

<To be filled after evaluation>

---

## Changelog

- 2025-03-06 Experiment created for ru-giga and ru-tpro vocabulary adaptation.
- 2025-03-07 Added projection-based variants for comparison.
