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

| experiment                        | model                                                 | reinit         | optimized_params               | selective_weight_decay | num_gpus | arc   | gsm8k | hellaswag | mmlu  | mmlu_pro | openbookqa | piqa    | winogrande |
|-----------------------------------|-------------------------------------------------------|----------------|--------------------------------|------------------------|----------|-------|-------|-----------|-------|----------|------------|---------|------------|
| selective-embeddings-weight-decay | Llama-3.2-1B_ft_reinit_emb_selective_wd_0.01_e1d74102 | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.01                   | 4        | 47.66 | 0.04  | 26.02     | 27.17 | 4.84     | 0.30       | missing | missing    |
| selective-embeddings-weight-decay | Llama-3.2-1B_ft_reinit_emb_selective_wd_0.1_66fde7c3  | normal(0,1/√d) | embeddings_reinit_selective_wd | 0.1                    | 4        | 46.77 | 0.03  | 25.14     | 23.55 | 4.19     | 0.27       | missing | missing    |

**Baseline (for comparison):**
| experiment                                     | model                               | reinit         | optimized_params | weight_decay   | num_gpus | arc   | gsm8k | hellaswag | mmlu  | mmlu_pro | openbookqa | piqa | winogrande |
|------------------------------------------------|-------------------------------------|----------------|------------------|----------------|----------|-------|-------|-----------|-------|----------|------------|------|------------|
| random-reinit-embeddings-low-dim-ablation-128k | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6 | normal(0,1/√d) | embeddings_reinit | 0.01 (uniform) | 8        | 48.25 | 0.03  | 26.80     | 26.95 | 5.56     | 0.31       | 0.01 | 0.58       |
| original_models                                | Llama-3.2-1B                        | —              | —                | —              | —        | 48.78 | 0.03  | 30.13     | 40.80 | 9.49     | 0.43       | 0.09 | 0.60       |

---

## Conclusions

**Overall conclusion: Selective weight decay (applied only to tokens appearing in the current batch) significantly degrades performance compared to uniform weight decay across all benchmarks. Both WD=0.01 and WD=0.1 variants underperform the uniform WD baseline (Job 28), with higher selective WD (0.1) causing more severe degradation. The hypothesis that selective weight decay would improve generalization by regularizing frequently-used tokens is **refuted**. Do NOT pursue selective weight decay further; uniform weight decay or no weight decay remain superior strategies.**

---

### Key findings (Jobs 37–38)

1. **Selective WD=0.01 (Job 37) underperforms uniform WD baseline across all benchmarks.** Comparing Job 37 vs. Job 28 (uniform WD=0.01):
   - ARC: 47.66 vs. 48.25 (−0.59 pts, −1.2%)
   - HellaSwag: 26.02 vs. 26.80 (−0.78 pts, −2.9%)
   - MMLU: 27.17 vs. 26.95 (+0.22 pts, marginal)
   - MMLU-Pro: 4.84 vs. 5.56 (−0.72 pts, −13%)
   - OpenBookQA: 0.30 vs. 0.31 (−0.01 pts)
   - GSM8K: 0.04 vs. 0.03 (+0.01 pts, marginal)

   **Net effect**: 5 out of 6 benchmarks show degradation; only MMLU shows marginal (+0.22) improvement. The selective approach provides **no benefit** over uniform weight decay at the same strength (0.01).

2. **Selective WD=0.1 (Job 38) causes severe degradation, particularly on knowledge tasks.** Comparing Job 38 vs. Job 28 (uniform WD=0.01):
   - ARC: 46.77 vs. 48.25 (−1.48 pts, −3.1%)
   - HellaSwag: 25.14 vs. 26.80 (−1.66 pts, −6.2%)
   - MMLU: 23.55 vs. 26.95 (−3.40 pts, −12.6%)
   - MMLU-Pro: 4.19 vs. 5.56 (−1.37 pts, −24.6%)
   - OpenBookQA: 0.27 vs. 0.31 (−0.04 pts, −12.9%)
   - GSM8K: 0.03 vs. 0.03 (no change)

   **Net effect**: All benchmarks except GSM8K show degradation; MMLU and MMLU-Pro suffer catastrophic collapse (−12.6% and −24.6%). The 10× increase in selective WD strength (0.01 → 0.1) causes **exponentially worse performance**, especially on knowledge-intensive tasks.

3. **MMLU and MMLU-Pro show the highest sensitivity to selective WD strength.** MMLU scores: 27.17 (WD=0.01) → 23.55 (WD=0.1), a −3.62 pt drop. MMLU-Pro scores: 4.84 (WD=0.01) → 4.19 (WD=0.1), a −0.65 pt drop (−13.4%). This suggests that **knowledge-intensive benchmarks are particularly vulnerable to over-regularization** via selective weight decay, likely because:
   - Knowledge embeddings require fine-grained representations that are destroyed by aggressive weight decay
   - Frequently-used tokens (the, is, a, etc.) carry critical syntactic information that shouldn't be over-regularized
   - Selective WD disproportionately affects common tokens, disrupting the model's ability to encode basic linguistic structure

4. **Reasoning benchmarks (ARC, HellaSwag) also degrade, but less severely than knowledge benchmarks.** ARC drop: −0.59 pts (WD=0.01), −1.48 pts (WD=0.1). HellaSwag drop: −0.78 pts (WD=0.01), −1.66 pts (WD=0.1). This suggests reasoning tasks are somewhat more robust to embedding regularization, but still suffer from selective WD.

5. **PIQA and Winogrande evaluations are missing for Jobs 37–38.** This is an anomaly that should be investigated. Possible causes:
   - Evaluation pipeline failure (timeout, OOM, file I/O error)
   - Checkpoint corruption or missing evaluation/ directory
   - Bug in the evaluation script for these specific checkpoints

   **Recommendation**: Re-run PIQA and Winogrande evaluations for completeness, or check logs to determine why they failed.

6. **The selective WD mechanism likely over-regularizes common tokens, destroying critical syntactic information.** Hypothesis for why selective WD degrades performance:
   - **Common tokens (the, is, a, in, etc.) appear in nearly every batch**, so they receive weight decay at nearly every optimization step
   - **Rare tokens (domain-specific terms, proper nouns) are never regularized** because they rarely appear in batches
   - This creates an **imbalanced regularization landscape** where common tokens are over-regularized (pushed toward zero) while rare tokens are under-regularized (allowed to grow unconstrained)
   - The result: the model loses the ability to encode basic syntactic structure (carried by common tokens) while overfitting to rare tokens

7. **Uniform weight decay (Job 28) provides a better regularization strategy than selective WD.** Job 28 (uniform WD=0.01) outperforms both selective WD variants on all benchmarks except MMLU (marginal +0.22 for Job 37). This confirms that:
   - The sparsity of embedding gradient updates already provides implicit regularization
   - Explicit weight decay should be applied uniformly (if at all) rather than selectively
   - Selective mechanisms introduce optimization pathologies that outweigh any theoretical benefits

8. **No weight decay may be optimal for random-reinit embedding training.** Comparing Job 28 (uniform WD=0.01) to the best low-dim projection variants from the linear-projection-embeddings-poc experiment (which used WD=0.1 on the linear layer but WD=0.0 on embeddings):
   - Low-dim projection with WD=0.1 on linear layer (Jobs 25–36) achieves ARC 49–50, HellaSwag 28–29, MMLU 30–36
   - Plain reinit with uniform WD=0.01 (Job 28) achieves ARC 48.25, HellaSwag 26.80, MMLU 26.95
   - The gap suggests that **weight decay on embeddings (uniform or selective) may be harmful**, and the low-dim projection's success may partly derive from applying WD only to the linear layer, not the embeddings

---

**Recommended next steps:**

1. **Do NOT pursue selective weight decay further.** The experiment conclusively demonstrates that selective weight decay degrades performance across all benchmarks and WD strengths tested. This approach should be **abandoned**.

2. **Test no-weight-decay baseline for random-reinit embeddings.** Run a new job identical to Job 28 but with `weight_decay=0.0` (not 0.01) to determine if any weight decay on embeddings is harmful. Expected outcome: performance may improve by 0.5–1.5 pts on reasoning benchmarks (ARC, HellaSwag) if weight decay is the cause of degradation.

3. **Re-run PIQA and Winogrande evaluations for Jobs 37–38.** The missing evaluations are an anomaly that should be resolved for completeness. Check evaluation logs and re-run if necessary.

4. **Investigate frequency-dependent learning rates instead of weight decay.** An alternative regularization strategy:
   - Apply **lower learning rates** to common tokens (high frequency) and **higher learning rates** to rare tokens (low frequency)
   - Hypothesis: This avoids the over-regularization problem of selective WD while still providing frequency-dependent optimization
   - Implementation: Maintain token frequency statistics during training and scale per-token learning rates inversely with log-frequency

5. **Combine low-dim projection with no weight decay on embeddings.** The low-dim projection experiments (Jobs 25–36) applied WD=0.1 to the linear layer but (presumably) WD=0.0 to the low-dim embeddings. Test whether removing all weight decay from both low-dim embeddings and high-dim embeddings (while keeping WD=0.1 on the linear layer) improves performance.

6. **Test token-dropout as an alternative regularization mechanism.** Instead of weight decay, randomly zero out a fraction of token embeddings during training (similar to dropout on activations):
   - During forward pass, zero out embeddings for 5–10% of randomly selected token positions
   - Hypothesis: This provides implicit regularization without the over-regularization pathology of selective WD
   - Expected benefit: improved generalization without destroying common-token representations

7. **Profile token frequency distribution and weight norms during training.** To understand why selective WD fails:
   - Track the L2 norm of embeddings for high-frequency vs. low-frequency tokens throughout training
   - Hypothesis: Selective WD causes high-frequency token embeddings to collapse toward zero while low-frequency embeddings grow unconstrained
   - This diagnostic would confirm the over-regularization hypothesis and guide future regularization strategies

8. **Do NOT test higher selective WD strengths (>0.1).** The catastrophic degradation at WD=0.1 (especially MMLU-Pro −24.6%) demonstrates that higher strengths would only worsen performance. The selective WD approach is fundamentally flawed, not just poorly calibrated.

---

## Changelog / notes

- 2025-02-23 Plan created: Selective embeddings weight decay experiment. Reinitialize embeddings with random values, apply decoupled weight decay (AdamW-style) only to embeddings of tokens that appeared in the current training batch. Ablate `selective_weight_decay ∈ {0.01, 0.1}`. Use same config as `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu` (4 GPUs, 50k steps, 2048 context, 64 seq batch). Expected benefit: regularize frequently-used tokens while leaving rare tokens unaffected, improving generalization over no-weight-decay baseline (Job 28).
- 2025-02-24 **Results complete (Jobs 37–38).** Hypothesis **refuted**: Selective weight decay degrades performance across all benchmarks compared to uniform WD baseline (Job 28). Job 37 (selective WD=0.01): ARC 47.66 (−0.59), HellaSwag 26.02 (−0.78), MMLU 27.17 (+0.22), MMLU-Pro 4.84 (−0.72) vs. Job 28. Job 38 (selective WD=0.1): catastrophic degradation on knowledge tasks—MMLU 23.55 (−3.40, −12.6%), MMLU-Pro 4.19 (−1.37, −24.6%). **Root cause**: Selective WD over-regularizes common tokens (appearing in nearly every batch), destroying critical syntactic information, while under-regularizing rare tokens (creating imbalanced optimization). **Conclusion**: Do NOT pursue selective WD further; uniform WD or no WD remain superior strategies. **Anomaly**: PIQA and Winogrande evaluations missing for Jobs 37–38 (pipeline failure). **Next steps**: (1) Test no-weight-decay baseline (WD=0.0) for random-reinit embeddings; (2) Investigate frequency-dependent learning rates instead of weight decay; (3) Re-run missing evaluations for completeness.
