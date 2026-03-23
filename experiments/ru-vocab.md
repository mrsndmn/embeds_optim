# Russian Vocabulary Adaptation

## Hypothesis

Adapt pretrained Llama 3.2 1B to Russian by extending tokenizer vocabulary and training on Russian text (`fineweb_edu_translated_ru`). Test three approaches:
1. Full model unfreeze with linear projection embeddings (low_dim=2048)
2. Full model unfreeze without projection (like original Llama)
3. LoRA adapters (r=256, rsLoRA) with linear projection embeddings (low_dim=2048)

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

### Baselines (before Russian vocab training)

| model                  | tokenizer | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ---------------------- | --------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-1B           | original  | 48.78 | 30.13     | 40.80 | 9.49     | 35.52  | 27.35        |
| Llama-3.2-ru-giga-1B   | ru-giga   | 48.95 | 30.08     | 40.80 | 9.63     | 20.78  | 25.02        |
| Llama-3.2-ru-tpro-1B   | ru-tpro   | 48.95 | 30.08     | 40.80 | 9.63     | 20.80  | 25.02        |

### Embeddings-only training results — Llama 1B

**Round 1 (10k steps, lr=5e-4):**

| model                                          | tokenizer | optimized_params                              | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ---------------------------------------------- | --------- | --------------------------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru_giga_emb_lmhead     | ru-giga   | embeddings_lm_head                            | —       | 33.64 | 7.34      | 2.11  | 3.12     | 22.20  | 0.50         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_lp_2048        | ru-giga   | embeddings_linear_projection_lm_head          | 2048    | 28.48 | 9.78      | 6.88  | 4.90     | 21.43  | 3.41         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_emb_lmhead     | ru-tpro   | embeddings_lm_head                            | —       | 34.65 | 17.65     | 5.75  | 3.25     | 21.81  | 0.43         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_lp_2048        | ru-tpro   | embeddings_linear_projection_lm_head          | 2048    | 29.29 | 13.38     | 0.05  | 3.35     | 20.96  | 0.00         |

**Round 2 (5k steps, lr=1e-4, no bias for LP):**

| model                                                        | tokenizer | optimized_params                              | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ------------------------------------------------------------ | --------- | --------------------------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru-giga_emb_lmhead_lr1e4             | ru-giga   | embeddings_lm_head                            | —       | 41.56 | 28.64     | 27.55 | 7.22     | 21.01  | 1.87         |
| Llama-3.2-ru-giga-1B_ft_ru-giga_emb_lp2048_nobias_lr1e4      | ru-giga   | embeddings_linear_projection_lm_head          | 2048    | 42.60 | 26.62     | 21.57 | 6.82     | 21.99  | 14.85        |

### Full model unfreeze results — Llama 1B

**Round 1 (5k steps, lr=5e-4):**

| model                                                    | tokenizer | optimized_params          | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| -------------------------------------------------------- | --------- | ------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru_giga_full_unfreeze            | ru-giga   | all_parameters            | —       | 22.17 | 0.00      | 0.00  | 0.00     | 23.19  | 0.00         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_full_unfreeze_lp_2048   | ru-giga   | all_parameters_lp         | 2048    | 28.00 | 0.00      | 0.00  | 0.42     | 33.18  | 0.00         |

**Round 2 (5k steps, lr=1e-4, no bias for LP):**

| model                                                           | tokenizer | optimized_params                         | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| --------------------------------------------------------------- | --------- | ---------------------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru-giga_full_lr1e4                      | ru-giga   | full                                     | —       | 39.65 | 22.94     | 25.46 | 0.46     | 29.51  | 0.42         |
| Llama-3.2-ru-giga-1B_ft_ru-giga_full_lp2048_nobias_lr1e4        | ru-giga   | full_unfreeze_with_linear_projection     | 2048    | 38.70 | 21.83     | 15.76 | 0.36     | 30.53  | 1.31         |

### LoRA results — Llama 1B (5k steps, lr=1e-4, r=256, rsLoRA)

| model                                                        | tokenizer | optimized_params                         | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ------------------------------------------------------------ | --------- | ---------------------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru_giga_lora_r256_lp_2048            | ru-giga   | lora_with_linear_projection              | 2048    | 23.57 | 0.00      | 0.00  | 0.00     | 20.30  | 0.00         |

### Performance comparison (Round 2, lr=1e-4, vs ru-giga baseline)

| model                                                           | Δ arc   | Δ hellaswag | Δ mmlu  | Δ mmlu_pro | Δ arc_ru | Δ hellaswag_ru |
| --------------------------------------------------------------- | ------- | ----------- | ------- | ---------- | -------- | -------------- |
| emb_lmhead_lr1e4                                                 | -7.39   | -1.44       | -13.25  | -2.41      | +0.23    | -23.15         |
| emb_lp2048_nobias_lr1e4                                          | -6.35   | -3.46       | -19.23  | -2.81      | +1.21    | -10.17         |
| full_lr1e4                                                       | -9.30   | -7.14       | -15.34  | -9.17      | +8.73    | -24.60         |
| full_lp2048_nobias_lr1e4                                         | -10.25  | -8.25       | -25.04  | -9.27      | +9.75    | -23.71         |
| lora_r256_lp_2048                                                | -25.38  | -30.08      | -40.80  | -9.63      | -0.48    | -25.02         |

---

## Conclusions

**All Russian vocabulary adaptation approaches degraded performance significantly.** However, the Round 2 experiments with lower learning rate (1e-4 vs 5e-4) showed substantially better results than Round 1, suggesting learning rate was a critical factor.

### Round 2 improvements over Round 1
- **Embeddings-only (lr=1e-4)**: 41.56 ARC vs 33.64 (Round 1), 28.64 HellaSwag vs 7.34, 27.55 MMLU vs 2.11. Much better English retention.
- **Full unfreeze (lr=1e-4)**: 39.65 ARC vs 22.17 (Round 1), 22.94 HellaSwag vs 0.00, 25.46 MMLU vs 0.00. No longer complete collapse.

### Key Findings
1. **Learning rate matters enormously**: lr=1e-4 dramatically outperformed lr=5e-4 across all settings
2. **Embeddings-only (lr=1e-4) is the best approach**: 41.56 ARC, 28.64 HellaSwag — closest to baseline with least degradation
3. **LP with no-bias gave best Russian HellaSwag**: 14.85 (emb_lp2048_nobias) vs 1.87 (emb_lmhead) — the linear projection helped with Russian HellaSwag specifically
4. **Full unfreeze (lr=1e-4)** improved Russian ARC significantly (+8.73–9.75) but at higher English cost
5. **LoRA (r=256, rsLoRA) completely collapsed**: 23.57 ARC, 0.00 everywhere else — worst approach
6. **Russian gains still modest**: Best ARC_ru was 30.53 (full+LP), up from 20.78 baseline, but still well below original Llama's 35.52

### Root Causes
- **Round 1 failures** were primarily due to too-high learning rate (5e-4) causing training instability
- **LoRA collapse**: LoRA with linear projection appears fundamentally incompatible with vocabulary adaptation — the low-rank adapter cannot properly adapt the interaction between new embeddings and the frozen backbone
- **English vs Russian trade-off**: All approaches sacrifice English capability for modest Russian gains

### Recommendation
The lower learning rate experiments showed this direction has some potential but remains impractical for production use. If continued:
- Use lr=1e-4 or lower
- Embeddings-only training preferred over full unfreeze
- Avoid LoRA for vocabulary adaptation
- Consider longer training schedules with more data

---

## Changelog

- 2025-03-06 Experiment created for ru-giga and ru-tpro vocabulary adaptation.
- 2025-03-07 Added projection-based variants for comparison.
- 2025-03-08 Evaluation completed; catastrophic failure observed across all variants.
- 2025-03-10 Added full model unfreeze experiments; results show complete model collapse (0.00 on most benchmarks).
- 2025-03-13 Added Round 2 results (lr=1e-4, 5k steps, no-bias LP). Much better retention than Round 1. Added LoRA results (collapsed). Updated conclusions. Final evaluation complete.
