# Selective embeddings weight decay

## Hypothesis

Test whether selective weight decay applied only to embeddings of tokens that appear in the current batch improves recovery from random embedding reinitialization.

---

## Setup

- **Default num_gpus:** 4
- **Instance type:** `a100.4gpu`
- **Artifact path:** `artifacts/experiments/selective-embeddings-weight-decay/`
- **Training function:** `selective_embeddings_weight_decay_experiments()` in `scripts/jobs/run_training.py`

---

## Results

### Selective weight decay ablation results — Llama 1B (Jobs 37–38)

| experiment | model | reinit | optimized_params | selective_weight_decay | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
| ---------- | ----- | ------ | ---------------- | ---------------------- | -------- | --- | ----- | --------- | ---- | -------- | ---------- | ---- | ---------- |
| selective-embeddings-weight-decay | Llama-3.2-1B_ft_reinit_emb_selective_wd_0.01_e1d74102 | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.01 | 4 | 47.66 | 0.04 | 26.02 | 27.17 | 4.84 | 0.30 | missing | missing |
| selective-embeddings-weight-decay | Llama-3.2-1B_ft_reinit_emb_selective_wd_0.1_66fde7c3 | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.1 | 4 | 46.77 | 0.03 | 25.14 | 23.55 | 4.19 | 0.27 | missing | missing |

**Baseline (for comparison):**
| experiment | model | reinit | optimized_params | weight_decay | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
| ---------- | ----- | ------ | ---------------- | ------------ | -------- | --- | ----- | --------- | ---- | -------- | ---------- | ---- | ---------- |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6 | normal(0,1/√d) | embeddings_reinit | 0.01 (uniform) | 8 | 48.25 | 0.03 | 26.80 | 26.95 | 5.56 | 0.31 | 0.01 | 0.58 |
| original_models | Llama-3.2-1B | — | — | — | — | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 | 0.09 | 0.60 |

---

## Conclusions

Selective weight decay underperformed the baseline and degraded performance, especially at `selective_weight_decay=0.1`. The hypothesis is not supported; this direction should not be prioritized.

---

## Changelog

- 2025-02-23 Experiment added.
- 2025-02-24 Results analyzed; selective WD marked as not promising.
