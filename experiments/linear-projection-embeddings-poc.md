# Linear projection embeddings POC

## Hypothesis

Test whether the linear projection trick for embeddings is beneficial for LLM tuning:
`inputs_embeds = linear(low_dim_emb(ids)) + high_dim_emb(ids)`.
The expected benefit is more stable and effective optimization than direct embedding updates.

---

## Setup

- **Default num_gpus:** 4 (some legacy jobs used 8)
- **Instance type:** `a100.4gpu` (some legacy jobs used `a100.8gpu`)
- **Artifact paths:**
  - `artifacts/experiments/random-reinit-embeddings-low-dim-ablation-128k/`
  - `artifacts/experiments/pretrained-init-embeddings-low-dim-projection/`
- **Training functions in `scripts/jobs/run_training.py`:**
  - `random_reinit_embeddings_low_dim_ablation_128k_experiments()`
  - `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu()`
  - `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu_muon()`
  - `pretrained_init_embeddings_low_dim_projection_experiments()`

---

## Results

### Random reinit + low-dim ablation results, ~128k token batch — Llama 1B (Jobs 25–36)

| experiment | model | reinit | optimized_params | low_dim | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
| ---------- | ----- | ------ | ---------------- | ------- | -------- | --- | ----- | --------- | ---- | -------- | ---------- | ---- | ---------- |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_128_b8fe464d | normal(0,1/√d) | embeddings_linear_projection_reinit | 128 | 8 | 48.21 | 0.03 | 26.20 | 27.48 | 5.08 | 0.31 | 0.00 | 0.58 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_256_1cf815cc | normal(0,1/√d) | embeddings_linear_projection_reinit | 256 | 8 | 46.09 | 0.03 | 26.14 | 26.89 | 4.10 | 0.30 | 0.00 | 0.56 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_512_60379301 | normal(0,1/√d) | embeddings_linear_projection_reinit | 512 | 8 | 49.21 | 0.03 | 28.76 | 31.85 | 6.06 | 0.38 | 0.07 | 0.58 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_768_2fcfd22d | normal(0,1/√d) | embeddings_linear_projection_reinit | 768 | 4 | 48.82 | 0.03 | 27.28 | 30.18 | 7.01 | 0.37 | 0.20 | 0.58 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_1024_dcab83ae | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024 | 8 | 49.97 | 0.03 | 28.88 | 33.83 | 7.41 | 0.39 | 0.06 | 0.59 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_1536_ac64c849 | normal(0,1/√d) | embeddings_linear_projection_reinit | 1536 | 4 | 50.08 | 0.04 | 29.38 | 35.03 | 6.53 | 0.40 | 0.11 | 0.61 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_2048_d5ff6da0 | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048 | 8 | 50.50 | 0.03 | 28.96 | 34.48 | 5.50 | 0.38 | 0.08 | 0.59 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_3072_4a687131 | normal(0,1/√d) | embeddings_linear_projection_reinit | 3072 | 4 | 49.95 | 0.03 | 29.67 | 36.41 | 7.11 | 0.39 | 0.20 | 0.59 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_4096_3c10f635 | normal(0,1/√d) | embeddings_linear_projection_reinit | 4096 | 4 | 49.38 | 0.04 | 28.69 | 35.29 | 6.57 | 0.40 | 0.10 | 0.59 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6 | normal(0,1/√d) | embeddings_reinit | — | 8 | 48.25 | 0.03 | 26.80 | 26.95 | 5.56 | 0.31 | 0.01 | 0.58 |
| original_models | Llama-3.2-1B | — | — | — | — | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 | 0.09 | 0.60 |

### Pretrained-init + low-dim projection results, ~128k token batch — Llama 1B (Jobs 39–41)

| experiment | model | init | optimized_params | low_dim | num_gpus | lr | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
| ---------- | ----- | ---- | ---------------- | ------- | -------- | -- | --- | ----- | --------- | ---- | -------- | ---------- | ---- | ---------- |
| pretrained-init-embeddings-low-dim-projection | Llama-3.2-1B_ft_pretrained_lp_emb_1024_e6383eb6 | pretrained + near-zero (std=1e-5) | embeddings_linear_projection_pretrained | 1024 | 4 | 5e-6 | 50.90 | 0.03 | 28.97 | 38.26 | 10.23 | 0.42 | missing | missing |
| pretrained-init-embeddings-low-dim-projection | Llama-3.2-1B_ft_pretrained_lp_emb_2048_ec7a7e4b | pretrained + near-zero (std=1e-5) | embeddings_linear_projection_pretrained | 2048 | 4 | 5e-6 | 50.58 | 0.04 | 29.41 | 38.40 | 9.84 | 0.42 | missing | missing |
| pretrained-init-embeddings-low-dim-projection | Llama-3.2-1B_ft_pretrained_lp_emb_3072_6c27bf42 | pretrained + near-zero (std=1e-5) | embeddings_linear_projection_pretrained | 3072 | 4 | 5e-6 | 50.62 | 0.04 | 29.37 | 38.43 | 9.82 | 0.41 | missing | missing |
| original_models | Llama-3.2-1B | — | — | — | — | — | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 | 0.09 | 0.60 |

**Baseline comparisons (random-reinit at same dimensions):**
| experiment | model | init | low_dim | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa |
| ---------- | ----- | ---- | ------- | --- | ----- | --------- | ---- | -------- | ---------- |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_1024_dcab83ae | random reinit | 1024 | 49.97 | 0.03 | 28.88 | 33.83 | 7.41 | 0.39 |
| pretrained-init-embeddings-low-dim-projection | Llama-3.2-1B_ft_pretrained_lp_emb_1024_e6383eb6 | pretrained | 1024 | 50.90 | 0.03 | 28.97 | 38.26 | 10.23 | 0.42 |
| **Δ (pretrained - random)** | — | — | 1024 | +0.93 | 0.00 | +0.09 | +4.43 | +2.82 | +0.03 |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_3072_4a687131 | random reinit | 3072 | 49.95 | 0.03 | 29.67 | 36.41 | 7.11 | 0.39 |
| pretrained-init-embeddings-low-dim-projection | Llama-3.2-1B_ft_pretrained_lp_emb_3072_6c27bf42 | pretrained | 3072 | 50.62 | 0.04 | 29.37 | 38.43 | 9.82 | 0.41 |
| **Δ (pretrained - random)** | — | — | 3072 | +0.67 | +0.01 | −0.30 | +2.02 | +2.71 | +0.02 |

### Muon optimizer results, ~128k token batch — Llama 1B (Jobs 42–44)

| experiment | model | reinit | optimized_params | optimizer | low_dim | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
| ---------- | ----- | ------ | ---------------- | --------- | ------- | -------- | --- | ----- | --------- | ---- | -------- | ---------- | ---- | ---------- |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_muon_1024_a6c4fd14 | normal(0,1/√d) | embeddings_linear_projection_reinit_muon | Muon (linear) + AdamW (embeds) | 1024 | 4 | 48.40 | 0.02 | 28.20 | 31.43 | 5.13 | 0.37 | missing | missing |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_muon_2048_79427cb1 | normal(0,1/√d) | embeddings_linear_projection_reinit_muon | Muon (linear) + AdamW (embeds) | 2048 | 4 | 49.35 | 0.03 | 28.44 | 32.57 | 6.42 | 0.36 | missing | missing |
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_lp_emb_muon_3072_5d224ccc | normal(0,1/√d) | embeddings_linear_projection_reinit_muon | Muon (linear) + AdamW (embeds) | 3072 | 4 | 48.89 | 0.03 | 28.34 | 33.02 | 5.43 | 0.34 | missing | missing |
| original_models | Llama-3.2-1B | — | — | — | — | — | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 | 0.09 | 0.60 |

**Direct comparison: Muon vs. AdamW at same dimensions**
| optimizer | low_dim | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | Δ ARC | Δ MMLU | Δ MMLU-Pro |
| --------- | ------- | --- | ----- | --------- | ---- | -------- | ---------- | ----- | ------ | ---------- |
| AdamW | 1024 | 49.97 | 0.03 | 28.88 | 33.83 | 7.41 | 0.39 | — | — | — |
| Muon | 1024 | 48.40 | 0.02 | 28.20 | 31.43 | 5.13 | 0.37 | -1.57 | -2.40 | -2.28 |
| AdamW | 2048 | 50.50 | 0.03 | 28.96 | 34.48 | 5.50 | 0.38 | — | — | — |
| Muon | 2048 | 49.35 | 0.03 | 28.44 | 32.57 | 6.42 | 0.36 | -1.15 | -1.91 | +0.92 |
| AdamW | 3072 | 49.95 | 0.03 | 29.67 | 36.41 | 7.11 | 0.39 | — | — | — |
| Muon | 3072 | 48.89 | 0.03 | 28.34 | 33.02 | 5.43 | 0.34 | -1.06 | -3.39 | -1.68 |

---

## Conclusions

Overall, the projection architecture is useful, and pretrained-init projection clearly outperforms random-reinit for knowledge retention (especially MMLU and MMLU-Pro). The best pretrained configuration is low_dim=1024, which gives strong performance with lower parameter overhead.

For random reinit, performance improves substantially for low_dim in the 1024–3072 range; low_dim=3072 gives best knowledge recovery, while lower dimensions are weaker.

Muon did not improve outcomes in this setup and usually underperformed AdamW.

---

## Changelog

- 2025-02-17 Initial POC created.
- 2025-02-19 Added random-reinit low-dim ablation jobs.
- 2025-02-22 Expanded ablation with more low-dim values on 4 GPUs.
- 2025-02-23 Added full benchmark coverage and updated conclusions.
- 2025-02-26 Added pretrained-init projection jobs.
- 2025-02-27 Added Muon optimizer jobs.
- 2025-02-28 Muon results analyzed; kept AdamW as preferred optimizer.
