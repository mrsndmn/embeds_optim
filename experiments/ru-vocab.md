# Russian Vocabulary Adaptation

## Hypothesis / goal

Adapt pretrained English LLMs (Llama 3.2 1B) to Russian language by extending the tokenizer vocabulary with Russian tokens and finetuning only the embedding layer (backbone frozen) on Russian text data. The hypothesis is that the pretrained backbone can be reused for Russian without full model retraining by learning new embeddings for Russian tokens while keeping the transformer layers frozen. This approach aims to achieve reasonable Russian language performance with minimal compute compared to training from scratch or full model finetuning.

We test two Russian tokenizer variants:
- **ru-giga**: Extended tokenizer trained on the Giga dataset
- **ru-tpro**: Extended tokenizer trained on the Tpro dataset

Both start from pretrained Llama-3.2-1B checkpoints with extended vocabularies and are finetuned on `fineweb_edu_translated_ru` (Russian-translated FineWeb-Edu corpus).

---

## Setup

- **Base model(s):**
  - `artifacts/experiments/original_models/Llama-3.2-ru-giga-1B` (Llama 3.2 1B with ru-giga tokenizer, extended vocab)
  - `artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B` (Llama 3.2 1B with ru-tpro tokenizer, extended vocab)
- **Training config:**
  - `num_gpus`: 4
  - `instance_type`: `a100.4gpu`
  - `per_device_train_batch_size`: 4 (recommended for 1B)
  - `gradient_accumulation_steps`: 8 → `total_batch_size = 4 × 4 × 8 = 128` sequences ≈ 262k tokens
  - `max_sequence_length`: 2048
  - `max_steps`: 50 000
  - `warmup_steps`: 1 000
  - `save_steps`: 5 000 (10 checkpoints total)
  - `limit_dataset_items`: 0 (no limit, full dataset)
  - `dataset`: `fineweb_edu_translated_ru`
  - `optimized_params`: `embeddings_lm_head` (train embed_tokens + lm_head, freeze backbone)
  - `learning_rate`: 3e-4 (default)
  - `weight_decay`: 0.01 (default)
- **Artifact paths:** `artifacts/experiments/ru-vocab/<model_name>/checkpoint-<step>/`

---

## Code changes

### Model / tokenizer files to modify

None. Use the existing extended-vocab checkpoints as-is:
- `artifacts/experiments/original_models/Llama-3.2-ru-giga-1B`
- `artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B`

### Trainer files to modify

**Jobs 45–46 (embeddings + lm_head):**
None. Use existing `optimized_params="embeddings_lm_head"` mode which:
1. Freezes all model parameters (backbone)
2. Unfreezes `model.model.embed_tokens` and `model.lm_head` for training
3. Applies standard AdamW optimizer with default hyperparameters

Note: We train BOTH embed_tokens (input embeddings) and lm_head (output projection) because the extended vocabulary adds new rows to both layers that need to be learned.

**Jobs 47–48 (low-dim projection with lm_head unfrozen):**
Use new `optimized_params="embeddings_linear_projection_pretrained_lm_head"` mode (similar to `embeddings_linear_projection_pretrained` but with lm_head unfrozen). This mode:
1. Freezes all model parameters including the pretrained high_dim embeddings (original embed_tokens) and backbone
2. Creates a composite embedding module: `inputs_embeds = linear(low_dim_embed(input_ids)) + high_dim_embed(input_ids)`
3. Initializes `low_dim_embed` and `linear` with near-zero values (std=1e-5) to avoid catastrophic interference
4. Trains `low_dim_embed`, `linear`, and `lm_head` with weight decay on the linear layer (0.1)
5. Uses default learning rate (5e-5) rather than the lower LR (5e-6) used in pretrained-init experiments

The projection architecture is already implemented in `src/my/models/llama/modeling_llama.py` and `src/my/trainer/build_model_tokenizer.py`. The new `embeddings_linear_projection_pretrained_lm_head` mode was added specifically for vocabulary extension scenarios where both the projection path and output layer need to be trained.

---

## Jobs

### Russian vocabulary adaptation — Llama 1B, extended vocab, ~262k token batch

**Motivation:** Test whether pretrained English LLM backbones can be adapted to Russian by training only the embedding layer on Russian text, comparing two tokenizer variants (ru-giga and ru-tpro) extended with Russian vocabulary.

**Training config:**
- `num_gpus`: 4, `instance_type`: `a100.4gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 8 → `total_batch_size = 4 × 4 × 8 = 128` sequences ≈ 262 144 tokens (2× the baseline experiments)
- `max_sequence_length`: 2048
- `max_steps`: 50 000, `warmup_steps`: 1 000
- `save_steps`: 5 000 (10 checkpoints total)
- `limit_dataset_items`: 0 (no limit)
- `dataset`: `fineweb_edu_translated_ru`
- `optimized_params`: `embeddings_lm_head`
- `learning_rate`: 3e-4
- `weight_decay`: 0.01

| # | Description | Base model | Tokenizer | Dataset | optimized_params | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps |
|---|-------------|------------|-----------|---------|-----------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|-----------|--------------|
| 45 | Llama 1B ru-giga, embeddings + lm_head, 262k-tok | Llama-3.2-ru-giga-1B | ru-giga | fineweb_edu_translated_ru | embeddings_lm_head | 4 | a100.4gpu | 128 | ~262 144 | 8 | 4 | 2048 | 50 000 | 1 000 |
| 46 | Llama 1B ru-tpro, embeddings + lm_head, 262k-tok | Llama-3.2-ru-tpro-1B | ru-tpro | fineweb_edu_translated_ru | embeddings_lm_head | 4 | a100.4gpu | 128 | ~262 144 | 8 | 4 | 2048 | 50 000 | 1 000 |
| 47 | Llama 1B ru-giga, low-dim projection (2048) + lm_head, 262k-tok | Llama-3.2-ru-giga-1B | ru-giga | fineweb_edu_translated_ru | embeddings_linear_projection_pretrained_lm_head | 4 | a100.4gpu | 128 | ~262 144 | 8 | 4 | 2048 | 50 000 | 1 000 |
| 48 | Llama 1B ru-tpro, low-dim projection (2048) + lm_head, 262k-tok | Llama-3.2-ru-tpro-1B | ru-tpro | fineweb_edu_translated_ru | embeddings_linear_projection_pretrained_lm_head | 4 | a100.4gpu | 128 | ~262 144 | 8 | 4 | 2048 | 50 000 | 1 000 |

**Jobs 45–46 (embeddings + lm_head):** Direct training of input embeddings (embed_tokens) and output projection (lm_head) for the extended Russian vocabulary. This is the baseline approach.

**Jobs 47–48 (low-dim projection + lm_head):** Use the linear projection architecture from the `linear-projection-embeddings-poc` experiment with `low_dim=2048`, but with lm_head unfrozen. This tests whether the projection approach provides benefits for Russian vocabulary adaptation beyond direct embedding training. Config: pretrained high_dim embeddings (frozen), near-zero init for low_dim embeddings and linear projection (std=1e-5), `optimized_params=embeddings_linear_projection_pretrained_lm_head`, `embedding_low_dim=2048`, `weight_decay=0.1` (applied to linear projection), `learning_rate=5e-5` (default, not the lower 5e-6 from pretrained-init experiments).

**To be implemented in `scripts/jobs/run_training.py`** as `ru_vocab_experiments()`; output dirs under `artifacts/experiments_in_progress/ru-vocab/<model_slug>_<description_short>_<cmd_hash>`.

**Baseline comparisons:**
- **Original English models** (from `original_models` experiment):
  - Llama-3.2-1B: ARC 48.78, HellaSwag 30.13, MMLU 40.80, MMLU-Pro 9.49
  - Evaluate on English benchmarks (ARC, HellaSwag, MMLU, MMLU-Pro) to measure catastrophic forgetting
- **Russian benchmarks**:
  - Evaluate on Russian benchmarks (ARC_ru, HellaSwag_ru) to measure Russian language acquisition
  - Note: Russian evaluations are automatically enabled for checkpoints under `ru-vocab` experiment (see `src/my/constants.py:should_run_ru_benchmarks()`)

**Expected outcomes:**
- **English benchmark degradation**: Embeddings-only training on Russian data may cause catastrophic forgetting on English benchmarks (expected 20–50% drop on ARC/HellaSwag/MMLU)
- **Russian benchmark improvement**: Models should show non-trivial performance on Russian benchmarks (target: >30% on ARC_ru, >40% on HellaSwag_ru) compared to near-random baseline
- **Tokenizer comparison**: ru-giga vs. ru-tpro may show differences in convergence speed or final performance depending on tokenizer quality
- **Projection vs. direct training (Jobs 47–48 vs. 45–46)**: The low-dim projection architecture (with lm_head unfrozen) may provide:
  1. **Better knowledge retention**: Less catastrophic forgetting on English benchmarks compared to direct embedding training, thanks to frozen pretrained high_dim embeddings
  2. **Comparable or better Russian acquisition**: Similar or improved Russian benchmark performance while preserving more English capability
  3. **More stable training**: Near-zero projection initialization prevents destabilization of pretrained backbone features

  Note: Uses standard LR (5e-5) rather than the lower LR (5e-6) used in pretrained-init experiments, since vocabulary adaptation requires learning new token representations.

  This comparison directly tests whether the projection benefits observed in the `linear-projection-embeddings-poc` experiment (better MMLU/MMLU-Pro retention) generalize to cross-lingual vocabulary adaptation.

---

## Results

<!-- BEGIN GENERATED TABLES: replace this block with output of script that reads artifacts/experiments/.../evaluation/*.json -->

### Russian vocabulary adaptation results — Llama 1B (Jobs 45–48)

| experiment | model | tokenizer | dataset | optimized_params | low_dim | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | arc_ru | hellaswag_ru |
|------------|-------|-----------|---------|-----------------|---------|----------|-----|-------|-----------|------|----------|------------|--------|--------------|
| ru-vocab | Llama-3.2-ru-giga-1B | ru-giga | fineweb_edu_translated_ru | embeddings_lm_head | — | 4 | — | — | — | — | — | — | — | — |
| ru-vocab | Llama-3.2-ru-tpro-1B | ru-tpro | fineweb_edu_translated_ru | embeddings_lm_head | — | 4 | — | — | — | — | — | — | — | — |
| ru-vocab | Llama-3.2-ru-giga-1B | ru-giga | fineweb_edu_translated_ru | embeddings_linear_projection_pretrained_lm_head | 2048 | 4 | — | — | — | — | — | — | — | — |
| ru-vocab | Llama-3.2-ru-tpro-1B | ru-tpro | fineweb_edu_translated_ru | embeddings_linear_projection_pretrained_lm_head | 2048 | 4 | — | — | — | — | — | — | — | — |

**Baseline (for comparison):**
| experiment | model | tokenizer | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa |
|------------|-------|-----------|-----|-------|-----------|------|----------|------------|
| original_models | Llama-3.2-1B | original | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 |

<!-- END GENERATED TABLES -->

---

## Conclusions

<To be filled after evaluation>

**Key questions to answer:**
1. Does embeddings-only training enable Russian language acquisition while preserving English performance?
2. What is the trade-off between English forgetting and Russian acquisition?
3. Which tokenizer (ru-giga vs. ru-tpro) provides better performance?
4. How do Russian benchmark scores compare to random baseline (~25% for 4-choice tasks)?
5. **Does the low-dim projection architecture (Jobs 47–48) reduce catastrophic forgetting compared to direct training (Jobs 45–46)?**
6. **Is there a trade-off between English retention and Russian acquisition when using projection vs. direct training?**

---

## Changelog / notes

- 2025-03-06 Plan created: Russian vocabulary adaptation experiment. Finetune Llama 1B with extended Russian vocab (ru-giga and ru-tpro tokenizers) on `fineweb_edu_translated_ru`, training embeddings (embed_tokens) + output projection (lm_head) while freezing backbone. Two jobs: ru-giga (Job 45) and ru-tpro (Job 46). 4 GPUs, 50k steps, 2048 context, 128 seq batch (~262k tokens). Evaluate on both English benchmarks (measure forgetting) and Russian benchmarks (measure acquisition). Checkpoints already exist at `artifacts/experiments/original_models/Llama-3.2-ru-{giga,tpro}-1B`. Changed optimized_params from "embeddings" to "embeddings_lm_head" to properly train both input embeddings and output projection for the extended vocabulary.
- 2025-03-07 **Added low-dim projection jobs (Jobs 47–48)**: Following the success of the `linear-projection-embeddings-poc` experiment (pretrained-init Jobs 39–41 showed superior knowledge retention vs. direct training), added comparison jobs using the projection architecture with `low_dim=2048` for both ru-giga and ru-tpro tokenizers. Created new `embeddings_linear_projection_pretrained_lm_head` mode that trains both the projection path (low_dim embeddings + linear layer) AND the lm_head simultaneously, while keeping pretrained high_dim embeddings and backbone frozen. This allows the output layer to adapt to the new Russian vocabulary. Config: `optimized_params=embeddings_linear_projection_pretrained_lm_head`, `weight_decay=0.1`, near-zero init (std=1e-5) for low_dim embeddings and linear projection, `learning_rate=5e-5` (default, not the lower 5e-6 from pretrained-init). Hypothesis: Projection approach will reduce catastrophic forgetting on English benchmarks while maintaining comparable Russian acquisition vs. direct embedding training (Jobs 45–46). This tests whether projection benefits generalize to cross-lingual vocabulary adaptation.
