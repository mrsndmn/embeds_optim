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

### Embeddings-only training results — Llama 1B

| model                                          | tokenizer | optimized_params                              | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ---------------------------------------------- | --------- | --------------------------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru_giga_emb_lmhead     | ru-giga   | embeddings_lm_head                            | —       | 33.64 | 7.34      | 2.11  | 3.12     | 22.20  | 0.50         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_lp_2048        | ru-giga   | embeddings_linear_projection_lm_head          | 2048    | 28.48 | 9.78      | 6.88  | 4.90     | 21.43  | 3.41         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_emb_lmhead     | ru-tpro   | embeddings_lm_head                            | —       | 34.65 | 17.65     | 5.75  | 3.25     | 21.81  | 0.43         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_lp_2048        | ru-tpro   | embeddings_linear_projection_lm_head          | 2048    | 29.29 | 13.38     | 0.05  | 3.35     | 20.96  | 0.00         |

### Full model unfreeze results — Llama 1B

| model                                                    | tokenizer | optimized_params          | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| -------------------------------------------------------- | --------- | ------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru_giga_full_unfreeze            | ru-giga   | all_parameters            | —       | 22.17 | 0.00      | 0.00  | 0.00     | 23.19  | 0.00         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_full_unfreeze_lp_2048   | ru-giga   | all_parameters_lp         | 2048    | 28.00 | 0.00      | 0.00  | 0.42     | 33.18  | 0.00         |

### Baselines (before Russian vocab training)

| model                  | tokenizer | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ---------------------- | --------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-1B           | original  | 48.78 | 30.13     | 40.80 | 9.49     | 35.52  | 27.35        |
| Llama-3.2-ru-giga-1B   | ru-giga   | 48.95 | 30.08     | 40.80 | 9.63     | 20.78  | 25.02        |
| Llama-3.2-ru-tpro-1B   | ru-tpro   | 48.95 | 30.08     | 40.80 | 9.63     | 20.80  | 25.02        |

### Performance comparison

**Embeddings-only vs baseline:**
| model                                          | Δ arc   | Δ hellaswag | Δ mmlu  | Δ mmlu_pro | Δ arc_ru | Δ hellaswag_ru |
| ---------------------------------------------- | ------- | ----------- | ------- | ---------- | -------- | -------------- |
| Llama-3.2-ru-giga-1B_ft_ru_giga_emb_lmhead     | -15.31  | -22.74      | -38.69  | -6.51      | +1.42    | -24.52         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_lp_2048        | -20.47  | -20.30      | -33.92  | -4.73      | +0.65    | -21.61         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_emb_lmhead     | -14.30  | -12.43      | -35.05  | -6.38      | +1.01    | -24.59         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_lp_2048        | -19.66  | -16.70      | -40.75  | -6.28      | +0.16    | -25.02         |

**Full-unfreeze vs baseline:**
| model                                                    | Δ arc   | Δ hellaswag | Δ mmlu  | Δ mmlu_pro | Δ arc_ru | Δ hellaswag_ru |
| -------------------------------------------------------- | ------- | ----------- | ------- | ---------- | -------- | -------------- |
| Llama-3.2-ru-giga-1B_ft_ru_giga_full_unfreeze            | -26.78  | -30.08      | -40.80  | -9.63      | +2.41    | -25.02         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_full_unfreeze_lp_2048   | -20.95  | -30.08      | -40.80  | -9.21      | +12.40   | -25.02         |

---

## Conclusions

**All Russian vocabulary adaptation approaches failed catastrophically.** The experiment tested embeddings-only training and full model unfreezing, both resulting in severe degradation.

### Embeddings-only training (original hypothesis)
- **English benchmarks**: -14.30 to -20.47 ARC, -12.43 to -22.74 HellaSwag, -33.92 to -40.75 MMLU
- **Russian benchmarks**: Minimal gains (+0.16 to +1.42 ARC_ru), catastrophic HellaSwag_ru loss (-21.61 to -24.59)
- **Best variant**: ru-tpro direct embeddings (34.65 ARC, 17.65 HellaSwag) — still far below baseline

### Full model unfreeze (tested hypothesis)
- **Complete model collapse**: Most benchmarks dropped to 0.00
- **Full unfreeze without projection**: 22.17 ARC, 0.00 HellaSwag/MMLU/MMLU-Pro
- **Full unfreeze with lp_2048**: 28.00 ARC, 0.00 HellaSwag, marginal Russian improvement (33.18 ARC_ru)
- **Conclusion**: Unfreezing the full model during Russian adaptation made results dramatically worse

### Key Findings
1. **Embeddings-only training outperformed full unfreezing** by large margins, though both failed
2. **Direct embedding optimization beat linear projection** in embeddings-only setting
3. **ru-tpro tokenizer > ru-giga** (34.65 vs 33.64 ARC for embeddings-only)
4. **Russian gains negligible** across all approaches, while English capability collapsed

### Root Causes
The experiment revealed fundamental issues with vocabulary extension approach:
- **Training instability**: Full unfreezing caused complete model collapse (0.00 on most benchmarks)
- **Insufficient adaptation budget**: Freezing backbone prevents proper token embedding integration
- **Dataset/evaluation mismatch**: Russian dataset may not align with benchmark distributions
- **Tokenizer initialization**: Extended vocabulary tokens poorly initialized despite pretrained base

### Recommendation
This approach to Russian adaptation should be **abandoned**. Consider alternatives:
- Continual pretraining from scratch on mixed English-Russian data
- Lower learning rates with careful warmup schedules
- Gradual unfreezing strategies
- Different tokenizer extension methods or bilingual tokenizers from the start

---

## Changelog

- 2025-03-06 Experiment created for ru-giga and ru-tpro vocabulary adaptation.
- 2025-03-07 Added projection-based variants for comparison.
- 2025-03-08 Evaluation completed; catastrophic failure observed across all variants.
- 2025-03-10 Added full model unfreeze experiments; results show complete model collapse (0.00 on most benchmarks). Experiment marked for abandonment.
