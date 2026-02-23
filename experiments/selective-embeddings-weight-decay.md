# Selective embeddings weight decay

## Hypothesis / goal

Test whether **selective weight decay** applied only to embeddings of tokens that appear in the current training batch enables better recovery from random embedding reinitialization compared to standard approaches (no weight decay or uniform weight decay). Typically, weight decay is not applied to embedding layers due to the sparsity of gradient updates. However, by tracking token usage statistics during gradient accumulation and applying decoupled weight decay (as in AdamW) exclusively to the embeddings of tokens that appeared in the batch, we hypothesize this will:

1. **Regularize frequently-used tokens** while leaving rare tokens unaffected
2. **Prevent overfitting** to common tokens seen early in training
3. **Improve generalization** by encouraging the model to learn more compact representations for frequently-used embeddings

This experiment uses Llama 1B with random embedding reinitialization (no low-dim projection) to isolate the effect of selective weight decay.

---

## Setup

- **Base model(s):** Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`). No tokenizer changes; use the base model tokenizer.
- **Training config:**
  - `num_gpus`: 4
  - `instance_type`: `a100.4gpu`
  - `per_device_train_batch_size`: 4 (recommended for 1B)
  - `gradient_accumulation_steps`: 4
  - `total_batch_size`: 64 sequences (~131k tokens = 64 × 2048)
  - `max_sequence_length`: 2048
  - `max_steps`: 50 000
  - `warmup_steps`: 1 000
  - `save_steps`: 5 000 (10 checkpoints total)
  - `limit_dataset_items`: 0 (no limit, full dataset)
  - `optimized_params`: `embeddings_reinit_selective_wd`
- **Artifact paths:** `artifacts/experiments/selective-embeddings-weight-decay/<model_slug>_<description_short>_<cmd_hash>/checkpoint-<step>/`

---

## Code changes

### Model / tokenizer files to modify

None. Use the base Llama model without modifications.

### Trainer files to modify

- **`src/my/trainer/arguments.py`**
  - Add `embeddings_reinit_selective_wd` to `AVAILABLE_OPTIMIZED_PARAMS`
  - Add `selective_weight_decay` (float) argument to specify the weight decay strength for selective application (e.g., 0.01, 0.1)

- **`src/my/trainer/build_model_tokenizer.py`**
  - For `optimized_params == "embeddings_reinit_selective_wd"`:
    1. Freeze all parameters
    2. Reinitialize `model.model.embed_tokens.weight` with `normal(mean=0, std=1/√hidden_size)` where `hidden_size = 2048` for Llama 1B → `std ≈ 0.022`
    3. Set `embed_tokens` to `requires_grad = True`
    4. **Do NOT apply standard weight decay** to embeddings (set `weight_decay = 0` for the embedding parameter in the optimizer)

- **`src/my/trainer/trainer.py` (or custom Trainer class)**
  - Implement selective weight decay mechanism:
    1. **During gradient accumulation**: Track token usage statistics across all batches in the accumulation window. Maintain a counter dict/tensor that records how many times each token ID appears in `input_ids` across all micro-batches.
    2. **After optimizer step** (after `optimizer.step()` but before `optimizer.zero_grad()`): Apply decoupled weight decay to `model.model.embed_tokens.weight` for only those token indices that appeared in the current training batch:
       ```python
       # Pseudo-code
       with torch.no_grad():
           for token_id in tokens_seen_in_batch:
               model.model.embed_tokens.weight[token_id] *= (1 - lr * selective_weight_decay)
       ```
    3. **Reset token usage counter** after each optimization step

**Implementation notes:**
- Decoupled weight decay (AdamW-style): Apply `weight *= (1 - lr * wd)` directly to the embedding weights after the optimizer step, not through the optimizer's built-in weight decay
- Token tracking should be efficient: use a set or boolean tensor to track which tokens appeared (no need to count frequencies, just presence/absence)
- The selective weight decay is applied **only to embeddings**, not to other model parameters
- Learning rate `lr` in the weight decay formula should be the current learning rate (after warmup/decay schedule)

---

## Jobs

### Selective weight decay ablation — Llama 1B, random reinit embeddings, ~128k token batch

**Motivation:** Test whether selective weight decay (applied only to tokens that appear in the current batch) improves recovery from random embedding reinitialization compared to no weight decay. This approach regularizes frequently-used tokens while leaving rare tokens unaffected, potentially improving generalization.

**Weight initialization details:**
- `nn.Embedding` (`embed_tokens`): reinitialize with `normal(mean=0, std=1/√d_model)` where `d_model = hidden_size = 2048` for Llama 1B → `std ≈ 0.022`
- Trainable: `embed_tokens` only (all other parameters frozen)
- `optimized_params`: `embeddings_reinit_selective_wd`

**Training config:**
- `num_gpus`: 4, `instance_type`: `a100.4gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 4 → `total_batch_size = 4 × 4 × 4 = 64` sequences ≈ 131k tokens
- `max_sequence_length`: 2048
- `max_steps`: 50 000, `warmup_steps`: 1 000
- `save_steps`: 5 000 (10 checkpoints total)
- `limit_dataset_items`: 0 (no limit)

| # | Description | reinit | optimized_params | selective_weight_decay | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps |
|---|-------------|--------|-----------------|------------------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|-----------|--------------|
| 37 | Llama 1B, random reinit embeds, selective WD=0.01, 128k-tok | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.01 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 |
| 38 | Llama 1B, random reinit embeds, selective WD=0.1, 128k-tok | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.1 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 |

**Baseline comparisons:**
- **Job 28** (from `linear-projection-embeddings-poc`): Llama 1B, random reinit embeds only, **no weight decay**, 8 GPUs, 128k-tok batch
  - Provides baseline performance for random reinit without any weight decay
  - Results: ARC 48.25, HellaSwag 26.80, MMLU 26.95, MMLU-Pro 5.56
- **Expected improvement**: Selective weight decay should improve generalization by regularizing frequently-used tokens, potentially improving benchmark scores by 1–3 pts on reasoning tasks (ARC, HellaSwag) and knowledge tasks (MMLU, MMLU-Pro)

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**To be implemented in `scripts/jobs/run_training.py`** as `selective_embeddings_weight_decay_experiments()`; output dirs under `artifacts/experiments_in_progress/selective-embeddings-weight-decay/<model_slug>_<description_short>_<cmd_hash>`.

---

## Results

### Selective weight decay ablation results — Llama 1B (Jobs 37–38)

<!-- BEGIN GENERATED TABLES: replace this block with output of results script -->

| experiment | model | reinit | optimized_params | selective_weight_decay | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
|------------|-------|--------|-----------------|------------------------|----------|-----|-------|-----------|------|----------|------------|------|------------|
| selective-embeddings-weight-decay | — | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.01 | 4 | — | — | — | — | — | — | — | — |
| selective-embeddings-weight-decay | — | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.1 | 4 | — | — | — | — | — | — | — | — |

**Baseline (for comparison):**
| experiment | model | reinit | optimized_params | weight_decay | num_gpus | arc | gsm8k | hellaswag | mmlu | mmlu_pro | openbookqa | piqa | winogrande |
|------------|-------|--------|-----------------|--------------|----------|-----|-------|-----------|------|----------|------------|------|------------|
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6 | normal(0,1/√d) | embeddings_reinit | 0.01 (uniform) | 8 | 48.25 | 0.03 | 26.80 | 26.95 | 5.56 | 0.31 | 0.01 | 0.58 |
| original_models | Llama-3.2-1B | — | — | — | — | 48.78 | 0.03 | 30.13 | 40.80 | 9.49 | 0.43 | 0.09 | 0.60 |

<!-- END GENERATED TABLES -->

---

## Conclusions

**To be filled after evaluation.**

Expected outcomes:
1. Selective weight decay (WD=0.01 or 0.1) should improve generalization compared to the no-weight-decay baseline (Job 28) or uniform weight decay
2. WD=0.01 may provide better balance between regularization and learning flexibility for rare tokens
3. WD=0.1 may over-regularize, especially for medium-frequency tokens, potentially degrading performance

If selective weight decay shows improvement:
- Next steps: combine with low-dim projection architecture (Jobs 25–36) to test if the benefits are additive
- Investigate frequency-dependent weight decay: apply stronger WD to high-frequency tokens, weaker WD to medium-frequency tokens

If selective weight decay shows no improvement or degrades performance:
- Hypothesis: The sparsity of embedding updates may already provide sufficient implicit regularization
- Alternative: Test learning-rate-based selective updates instead of weight decay

---

## Changelog / notes

- 2025-02-23 Plan created: Selective embeddings weight decay experiment. Reinitialize embeddings with random values, apply decoupled weight decay (AdamW-style) only to embeddings of tokens that appeared in the current training batch. Ablate `selective_weight_decay ∈ {0.01, 0.1}`. Use same config as `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu` (4 GPUs, 50k steps, 2048 context, 64 seq batch). Expected benefit: regularize frequently-used tokens while leaving rare tokens unaffected, improving generalization over no-weight-decay baseline (Job 28).
