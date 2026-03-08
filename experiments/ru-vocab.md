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

### Russian vocabulary adaptation results — Llama 1B (Jobs 45–48)

| model                                          | tokenizer | optimized_params                              | low_dim | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ---------------------------------------------- | --------- | --------------------------------------------- | ------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-ru-giga-1B_ft_ru_giga_emb_lmhead     | ru-giga   | embeddings_lm_head                            | —       | 33.64 | 7.34      | 2.11  | 3.12     | 22.20  | 0.50         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_lp_2048        | ru-giga   | embeddings_linear_projection_pretrained_lmhead| 2048    | 28.48 | 9.78      | 6.88  | 4.90     | 21.43  | 3.41         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_emb_lmhead     | ru-tpro   | embeddings_lm_head                            | —       | 34.65 | 17.65     | 5.75  | 3.25     | 21.81  | 0.43         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_lp_2048        | ru-tpro   | embeddings_linear_projection_pretrained_lmhead| 2048    | 29.29 | 13.38     | 0.05  | 3.35     | 20.96  | 0.00         |

**Baselines (before Russian vocab training):**
| model                  | tokenizer | arc   | hellaswag | mmlu  | mmlu_pro | arc_ru | hellaswag_ru |
| ---------------------- | --------- | ----- | --------- | ----- | -------- | ------ | ------------ |
| Llama-3.2-1B           | original  | 48.78 | 30.13     | 40.80 | 9.49     | 35.52  | 27.35        |
| Llama-3.2-ru-giga-1B   | ru-giga   | 48.95 | 30.08     | 40.80 | 9.63     | 20.78  | 25.02        |
| Llama-3.2-ru-tpro-1B   | ru-tpro   | 48.95 | 30.08     | 40.80 | 9.63     | 20.80  | 25.02        |

**Performance deltas (trained - baseline):**
| model                                          | Δ arc   | Δ hellaswag | Δ mmlu  | Δ mmlu_pro | Δ arc_ru | Δ hellaswag_ru |
| ---------------------------------------------- | ------- | ----------- | ------- | ---------- | -------- | -------------- |
| Llama-3.2-ru-giga-1B_ft_ru_giga_emb_lmhead     | -15.31  | -22.74      | -38.69  | -6.51      | +1.42    | -24.52         |
| Llama-3.2-ru-giga-1B_ft_ru_giga_lp_2048        | -20.47  | -20.30      | -33.92  | -4.73      | +0.65    | -21.61         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_emb_lmhead     | -14.30  | -12.43      | -35.05  | -6.38      | +1.01    | -24.59         |
| Llama-3.2-ru-tpro-1B_ft_ru_tpro_lp_2048        | -19.66  | -16.70      | -40.75  | -6.28      | +0.16    | -25.02         |

---

## Conclusions

**The Russian vocabulary adaptation experiment failed catastrophically.** All trained models show severe performance degradation across both English and Russian benchmarks:

### English Benchmarks
- **ARC**: -14.30 to -20.47 points (29-42% degradation)
- **HellaSwag**: -12.43 to -22.74 points (41-76% degradation)
- **MMLU**: -33.92 to -40.75 points (83-100% degradation)
- **MMLU-Pro**: -4.73 to -6.51 points (49-68% degradation)

### Russian Benchmarks
- **ARC_ru**: Only +0.16 to +1.42 points improvement (0.8-6.8%)
- **HellaSwag_ru**: -21.61 to -24.59 points catastrophic drop (86-98% degradation)

### Key Observations
1. **Direct embedding training (without projection) performed better** than linear projection variants
2. **ru-tpro tokenizer slightly outperformed ru-giga** (34.65 vs 33.64 ARC)
3. **Minimal Russian gains do not justify massive English losses**
4. The approach of training only embeddings and LM head on Russian text while freezing the backbone is insufficient

### Root Causes (Hypotheses)
- Extended Russian vocabulary tokens may be poorly initialized
- Training duration or learning rate may be inappropriate for embedding adaptation
- Freezing the backbone prevents the model from adapting its internal representations to the new token embeddings
- The Russian dataset quality or alignment with evaluation benchmarks may be poor

---

## Changelog

- 2025-03-06 Experiment created for ru-giga and ru-tpro vocabulary adaptation.
- 2025-03-07 Added projection-based variants for comparison.
- 2025-03-08 Evaluation completed; catastrophic failure observed across all variants.
