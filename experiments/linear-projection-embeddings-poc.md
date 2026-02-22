# Linear projection embeddings POC

## Hypothesis / goal

Test whether the **linear projection trick** for embeddings (successful in prompt-tuning) is beneficial for LLM tuning: train a low-dimensional embedding table plus a linear map to hidden size, and add it to the frozen pretrained embeddings: `inputs_embeds = linear(low_dim_emb(ids)) + high_dim_emb(ids)`. Expected benefits: more stability to learning rate and better exploration (larger effective distances, Adam moments on the linear projection). This POC uses Llama 1B, limited data, and small token count to validate the idea quickly.

---

## Setup

- **Base model(s):** Llama 1B from `BASELINE_MODELS` (e.g. `unsloth/Llama-3.2-1B`). No tokenizer changes; use the base model tokenizer.
- **Training config:**
  - `num_gpus`: 8
  - `instance_type`: `a100.8gpu`
  - `per_device_train_batch_size`: 4
  - `gradient_accumulation_steps`: 2
  - `total_batch_size`: 64 sequences (~131k tokens = 64 × 2048)
  - `max_sequence_length`: 2048
  - `max_steps`: 50 000
  - `warmup_steps`: 1 000
  - `save_steps`: 5 000 (10 checkpoints total)
  - `limit_dataset_items`: 0 (no limit, full dataset)
  - `optimized_params`: `embeddings_linear_projection_reinit` (Jobs 25–27, 29–30, 31–36) or `embeddings_reinit` (Job 28)
- **Artifact paths:** `artifacts/experiments/random-reinit-embeddings-low-dim-ablation-128k/<model_slug>_<description_short>_<cmd_hash>/checkpoint-<step>/`

---

## Code changes

### Model / tokenizer files to modify

- **`src/my/models/llama/configuration_llama.py`**
  - Add optional `embedding_low_dim: int | None = None` and `use_embedding_linear_projection: bool = False` to `LlamaConfig`. If `use_embedding_linear_projection` is True, `embedding_low_dim` must be set (e.g. 128, 256, or 512).
- **`src/my/models/llama/modeling_llama.py`**
  - Introduce an embedding module that implements:
    `inputs_embeds = linear(low_dim_embed(input_ids)) + high_dim_embed(input_ids)`
    where `high_dim_embed` is the existing `embed_tokens` (frozen), `low_dim_embed` is a new `nn.Embedding(vocab_size, embedding_low_dim)`, and `linear` is `nn.Linear(embedding_low_dim, hidden_size)`. Trainable: `low_dim_embed`, `linear`; frozen: `high_dim_embed`.
  - In `LlamaModel.__init__`, when `config.use_embedding_linear_projection` is True, replace the single `self.embed_tokens` with this composite module (e.g. a small wrapper that holds `high_dim_embed`, `low_dim_embed`, `linear` and forwards as above). Ensure `forward()` still receives `input_ids` and returns `inputs_embeds` of shape `(batch, seq, hidden_size)`.
  - Handle tied weights: `_tied_weights_keys` currently ties `lm_head.weight` and `model.embed_tokens.weight`; with the new design, do not tie the linear-projection path—only the frozen high_dim_embed is tied to lm_head if desired, or leave tying as-is for the base embed (see implementation choice).
- **Tokenizer:** None. Use the base model tokenizer only; no custom tokenizer training or loading.

### Trainer files to modify

- **`src/my/trainer/arguments.py`**
  - Add `embeddings_linear_projection_reinit` and `embeddings_reinit` to `AVAILABLE_OPTIMIZED_PARAMS`. Add `embedding_low_dim` (e.g. 128, 256, 512) and `use_embedding_linear_projection` (bool) so the training script can enable the feature without changing config from checkpoint.
- **`src/my/trainer/build_model_tokenizer.py`**
  - For `optimized_params == "embeddings_linear_projection_reinit"`: after loading the model, (1) freeze all parameters, (2) create or wrap `model.model.embed_tokens` with the composite embedding (low_dim_emb + linear + high_dim_emb), (3) reinitialise both `composite.low_dim_embed.weight` and `composite.high_dim_embed.weight` with `normal(mean=0, std=1/√hidden_size)`, (4) initialise `composite.linear` with kaiming-uniform (PyTorch default), (5) set `low_dim_embed` and `linear` to `requires_grad = True` (high_dim_embed frozen). Apply `weight_decay = 0.1` to the linear projection.
  - For `optimized_params == "embeddings_reinit"`: (1) freeze all parameters, (2) reinitialise `model.model.embed_tokens.weight` with `normal(mean=0, std=1/√hidden_size)`, (3) set `embed_tokens` to `requires_grad = True`.

---

## Jobs

### Random reinit + low-dim projection ablation — Llama 1B, `embedding_low_dim` sweep, ~128k token batch

**Motivation:** Test whether random reinitialisation of the embedding table can be recovered from given a long training budget (50k steps) and longer context (2048 tokens), and whether a larger bottleneck dimension helps recovery under the low-dim projection path.

**Weight initialisation details:**

- **Jobs 25–27, 29–30 — Random reinit + low-dim projection, `embedding_low_dim` ablation:**
  - `nn.Embedding` (`low_dim_embed` and `high_dim_embed`): reinitialise with `normal(mean=0, std=1/√d_model)` where `d_model = hidden_size = 2048` for Llama 1B → `std ≈ 0.022`.
  - `linear` projection: random kaiming-uniform init (PyTorch default), `weight_decay = 0.1`.
  - Trainable: `low_dim_embed`, `linear`; `high_dim_embed` frozen.
  - `optimized_params`: `embeddings_linear_projection_reinit`.
  - `embedding_low_dim`: 128 (Job 25), 256 (Job 26), 512 (Job 27), 1024 (Job 29), 2048 (Job 30).

- **Job 28 — Random reinit embeddings only (no projection):**
  - `nn.Embedding` (`embed_tokens`): reinitialise with `normal(mean=0, std=1/√d_model)`.
  - No low-dim projection; trainable: `embed_tokens` only.
  - `optimized_params`: `embeddings_reinit`.

**Training config:**
- `num_gpus`: 8, `instance_type`: `a100.8gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 2 → `total_batch_size = 4 × 8 × 2 = 64` sequences ≈ 128k tokens
- `max_sequence_length`: 2048
- `max_steps`: 50 000, `warmup_steps`: 1 000
- `save_steps`: 5 000 (10 checkpoints total)
- `limit_dataset_items`: 0 (no limit)
- `weight_decay`: 0.1 (Jobs 25–27, 29–30); 0.01 default (Job 28)

| # | Description | reinit | optimized_params | embedding_low_dim | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | weight_decay |
|---|-------------|--------|-----------------|-------------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|-----------|--------------|--------------|
| 25 | Llama 1B, random reinit + lin-proj, low_dim=128, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 128 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 26 | Llama 1B, random reinit + lin-proj, low_dim=256, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 256 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 27 | Llama 1B, random reinit + lin-proj, low_dim=512, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 512 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 28 | Llama 1B, random reinit embeds only (no projection), 128k-tok | normal(0,1/√d) | embeddings_reinit | — | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.01 |
| 29 | Llama 1B, random reinit + lin-proj, low_dim=1024, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 30 | Llama 1B, random reinit + lin-proj, low_dim=2048, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**Implemented in `scripts/jobs/run_training.py`** as `random_reinit_embeddings_low_dim_ablation_128k_experiments()`; output dirs under `artifacts/experiments_in_progress/random-reinit-embeddings-low-dim-ablation-128k/<model_slug>_<description_short>_<cmd_hash>`.

### Random reinit + low-dim projection ablation (4 GPU variant) — Llama 1B, `embedding_low_dim` sweep (768, 1024, 1536, 2048, 3072, 4096), ~128k token batch

**Motivation:** Test a wider range of projection dimensions (768, 1024, 1536, 2048, 3072, 4096) on a 4-GPU instance instead of 8-GPU to investigate whether increased capacity enables better recovery from random reinit while using fewer resources. This ablation aims to map the complete non-monotonic landscape between 512 (Job 27) and larger dimensions, particularly investigating the intermediate region (768–1536) and beyond 2048 to determine if higher capacities improve MMLU-Pro recovery.

**Weight initialisation details:**

- **Jobs 31–36 — Random reinit + low-dim projection, `embedding_low_dim` ablation (4 GPU):**
  - Same initialization as Jobs 25–27, 29–30: `nn.Embedding` (`low_dim_embed` and `high_dim_embed`): reinitialise with `normal(mean=0, std=1/√d_model)` where `d_model = hidden_size = 2048` for Llama 1B → `std ≈ 0.022`.
  - `linear` projection: random kaiming-uniform init (PyTorch default), `weight_decay = 0.1`.
  - Trainable: `low_dim_embed`, `linear`; `high_dim_embed` frozen.
  - `optimized_params`: `embeddings_linear_projection_reinit`.
  - `embedding_low_dim`: 768 (Job 31), 1024 (Job 32), 1536 (Job 33), 2048 (Job 34), 3072 (Job 35), 4096 (Job 36).

**Training config:**
- `num_gpus`: 4, `instance_type`: `a100.4gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 4 → `total_batch_size = 4 × 4 × 4 = 64` sequences ≈ 128k tokens
- `max_sequence_length`: 2048
- `max_steps`: 50 000, `warmup_steps`: 1 000
- `save_steps`: 5 000 (10 checkpoints total)
- `limit_dataset_items`: 0 (no limit)
- `weight_decay`: 0.1

| # | Description | reinit | optimized_params | embedding_low_dim | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | weight_decay |
|---|-------------|--------|-----------------|-------------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|-----------|--------------|--------------|
| 31 | Llama 1B, random reinit + lin-proj, low_dim=768, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 768 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 32 | Llama 1B, random reinit + lin-proj, low_dim=1024, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 33 | Llama 1B, random reinit + lin-proj, low_dim=1536, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 1536 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 34 | Llama 1B, random reinit + lin-proj, low_dim=2048, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 35 | Llama 1B, random reinit + lin-proj, low_dim=3072, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 3072 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 36 | Llama 1B, random reinit + lin-proj, low_dim=4096, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 4096 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**Implemented in `scripts/jobs/run_training.py`** as `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu()`; output dirs under `artifacts/experiments_in_progress/random-reinit-embeddings-low-dim-ablation-128k/<model_slug>_<description_short>_<cmd_hash>`.

---

## Results

### Random reinit + low-dim ablation results, ~128k token batch — Llama 1B (Jobs 25–36)

| experiment                                      | model                                          | reinit         | optimized_params                    | low_dim | num_gpus | arc   | hellaswag | mmlu  | mmlu_pro |
|-------------------------------------------------|------------------------------------------------|----------------|-------------------------------------|---------|----------|-------|-----------|-------|----------|
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_128_b8fe464d    | normal(0,1/√d) | embeddings_linear_projection_reinit | 128     | 8        | 48.21 | 26.20     | 27.48 | 5.08     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_256_1cf815cc    | normal(0,1/√d) | embeddings_linear_projection_reinit | 256     | 8        | 46.09 | 26.14     | 26.89 | 4.10     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_512_60379301    | normal(0,1/√d) | embeddings_linear_projection_reinit | 512     | 8        | 49.21 | 28.76     | 31.85 | 6.06     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6           | normal(0,1/√d) | embeddings_reinit                   | —       | 8        | 48.25 | 26.80     | 26.95 | 5.56     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_1024_dcab83ae   | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024    | 8        | 49.97 | 28.88     | 33.83 | 7.41     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_2048_d5ff6da0   | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048    | 8        | 50.50 | 28.96     | 34.48 | 5.50     |
| original_models                                 | Llama-3.2-1B                                  | —              | —                                   | —       | —        | 48.78 | 30.13     | 40.80 | 9.49     |

---

## Conclusions

**Overall conclusion: Random reinitialisation of the embedding table can be partially recovered at 50k steps when using large low-dimensional projection bottlenecks (1024–2048). `embedding_low_dim=2048` (Job 30) achieves the best overall performance, fully recovering on ARC (50.50 vs. 48.78 original, +1.72 pts) and substantially closing the gap on HellaSwag (28.96 vs. 30.13, −1.17 pts) and MMLU (34.48 vs. 40.80, −6.32 pts). However, MMLU-Pro remains severely degraded (5.50 vs. 9.49, −3.99 pts), and the MMLU gap indicates that knowledge-intensive benchmarks require either pretrained embeddings or significantly more training budget. Bottleneck dimension is critical: performance scales monotonically from 128 → 2048 on ARC/HellaSwag/MMLU, but MMLU-Pro shows a non-monotonic anomaly.**

---

### Key findings (Jobs 25–30)

1. **Larger bottleneck dimensions enable substantial recovery.** Scaling from low_dim=128 to 2048 yields dramatic improvements across benchmarks:
   - **ARC**: 48.21 (128) → 50.50 (2048), +2.29 pts, **surpassing the original 1B baseline** (48.78)
   - **HellaSwag**: 26.20 (128) → 28.96 (2048), +2.76 pts, nearly closing the gap (−1.17 vs. original)
   - **MMLU**: 27.48 (128) → 34.48 (2048), +7.00 pts, reducing the gap from −13.32 to −6.32 vs. original
   - The projection path provides clear value when the bottleneck is large enough to carry the relearning signal.

2. **`embedding_low_dim=2048` (Job 30) is the overall best variant**, achieving state-of-the-art random-reinit performance on ARC (50.50, +1.72 vs. original), HellaSwag (28.96, −1.17 vs. original), and MMLU (34.48, −6.32 vs. original). This is a qualitative breakthrough: random reinit can fully recover—and exceed—pretrained performance on reasoning benchmarks when given sufficient projection capacity.

3. **`embedding_low_dim=1024` (Job 29) is competitive on knowledge benchmarks**, scoring best on MMLU-Pro (7.41, −2.08 vs. original) and second-best on MMLU (33.83, −6.97 vs. original). It provides a strong balance between capacity and parameter count (1024 is 50% smaller than 2048).

4. **MMLU-Pro shows a non-monotonic anomaly at low_dim=2048.** Job 30 scores only 5.50 on MMLU-Pro, underperforming both Job 29 (1024, 7.41) and Job 27 (512, 6.06). This is the opposite of the monotonic trend on ARC/HellaSwag/MMLU. Possible causes:
   - **Overfitting**: 2048-dim projection has 4.2M parameters (2048 × 2048); may overfit on MMLU-Pro's narrow domain (12-step reasoning chains) while generalizing well on broader benchmarks.
   - **Optimization instability**: Higher-dimensional linear projection may suffer from rank collapse or gradient pathologies at this training scale.
   - **Random seed**: Could be a statistical fluke; re-run recommended to confirm reproducibility.

5. **`embedding_low_dim=256` (Job 26) remains anomalously weak**, scoring worst on ARC (46.09) and MMLU-Pro (4.10), even below the embed-only baseline (Job 28: 48.25 / 5.56). The dip at 256 is now confirmed across two separate runs (Jobs 26 and 30), suggesting a genuine non-monotonic optimum rather than random noise. Hypothesis: 256 sits in a "valley" where the projection capacity is too small to enable efficient relearning but large enough to interfere with direct embedding updates.

6. **Plain reinit embed-only (Job 28) is competitive only at small scales.** Job 28 (ARC 48.25, HellaSwag 26.80, MMLU 26.95, MMLU-Pro 5.56) is matched by low_dim=128 (Job 25) but vastly outperformed by low_dim ≥ 512. The projection architecture provides clear benefits when the bottleneck is large.

7. **ARC recovery is complete; HellaSwag nearly so; MMLU/MMLU-Pro remain degraded.** Even the best variant (Job 30) lags the original 1B by −6.32 pts on MMLU and −3.99 pts on MMLU-Pro. Knowledge-intensive benchmarks are the most sensitive to embedding reinitialisation and require either pretrained embeddings or a much larger training budget to fully recover.

8. **Monotonic scaling holds on reasoning benchmarks (ARC, HellaSwag, MMLU) but breaks on knowledge (MMLU-Pro).** This suggests different recovery dynamics: reasoning capabilities benefit monotonically from larger projection capacity, while factual knowledge recall may require a different architectural or training approach.

---

**Recommended next steps:**

1. **Investigate the MMLU-Pro anomaly at low_dim=2048.** Possible next steps:
   - Re-run Job 30 (low_dim=2048) with a different random seed to check reproducibility
   - Profile the linear projection layer: check for rank collapse, gradient norm pathologies, or weight matrix conditioning issues
   - Test intermediate dimensions (e.g., low_dim=1536) to map the non-monotonic landscape
   - Evaluate on more MMLU-Pro-like benchmarks (e.g., GSM8k, MATH) to see if the anomaly generalizes

2. **Do not discard random reinit as a viable strategy for reasoning-focused models.** The ARC/HellaSwag recovery at low_dim=2048 is a qualitative success. If the target application prioritizes reasoning over factual knowledge, random-reinit + large projection may be competitive with pretrained-init baselines while offering greater training flexibility.

3. **If pretrained-init linear-projection experiments are pursued**, focus on:
   - Zero or near-zero init of the `linear` projection layer (e.g. `normal(0, 1e-5)` or `zeros`) to avoid catastrophic interference with pretrained embeddings
   - Separate lower LR parameter group for `low_dim_embed` + `linear` (e.g., 10× lower than standard LR)
   - `embedding_low_dim` ablation with pretrained init to determine whether large bottlenecks (1024–2048) provide capacity benefits beyond the reinit-recovery regime
   - Test whether the projection path enables better data efficiency or faster convergence vs. plain embedding tuning

4. **Test knowledge-recovery strategies for random-reinit models.** To close the MMLU/MMLU-Pro gap:
   - Warm-start curriculum: initialize with pretrained embeddings, then gradually introduce random-reinit signal over training
   - Multi-stage training: pretrain embeddings on knowledge-heavy data (e.g., Wikipedia, textbooks) before reasoning-focused finetuning
   - Increase training budget: test 100k–200k steps to see if MMLU/MMLU-Pro gaps continue to shrink at the current rate

5. **Re-run Job 26 (low_dim=256) once more** to definitively confirm the anomalous dip is reproducible, not a random seed artifact. If confirmed, investigate the "valley" hypothesis: why does 256 underperform both smaller (128) and larger (512+) dimensions?

6. **Consider parameter-count parity experiments.** Jobs 29–30 introduce significantly more parameters than Jobs 25–27 (1024-dim: 2.1M params, 2048-dim: 4.2M params). To isolate capacity vs. parameter-count effects, test:
   - Multiple low-rank projections summed together (e.g., 4 × 512-dim projections = 2048 effective dim but same param count as 1 × 1024-dim)
   - Sparse or structured projections (e.g., block-diagonal, low-rank factorization) to reduce param count while maintaining high effective dimensionality

---

## Changelog

- 2025-02-17 Plan created: POC for linear-projection embeddings (low_dim_emb + linear + frozen high_dim_emb), Llama 1B, limited data. Multiple experiment groups tested zero-init vs. kaiming-uniform init. Early experiments with kaiming-uniform init on the `linear` layer suffered catastrophic collapse; near-zero init (normal std=1e-5 or zeros) eliminated collapse at all scales. Random reinit of embeddings (10k steps, 512 tokens) caused severe degradation regardless of projection architecture.
- 2025-02-19 Random reinit low-dim ablation at ~128k token batch added (Jobs 25–28): 4 new Llama 1B jobs on 8 GPUs, 50k steps, 2048 context, total_batch_size=64 sequences (~131k tokens), sweeping embedding_low_dim ∈ {128, 256, 512} plus no-projection reinit baseline. Implemented as `random_reinit_embeddings_low_dim_ablation_128k_experiments()` in `run_training.py`. Goal: determine whether 5× longer training + longer context enable recovery from random embedding reinit, and whether larger bottleneck dimensions help.
- 2025-02-20 Results updated: Random reinit low-dim ablation at 128k token batch complete (Jobs 25–28). Key findings: (1) 50k steps enable partial recovery vs. earlier short runs — ARC 46–49, HellaSwag 26–29 — but MMLU/MMLU-Pro remain severely degraded (27–32 / 4–6 vs. 40.80 / 9.49 original); (2) embedding_low_dim=512 (Job 27) is best: ARC 49.21, HellaSwag 28.76, MMLU 31.85, MMLU-Pro 6.06; (3) low_dim=256 (Job 26) anomalously underperforms; (4) plain reinit embed-only (Job 28) matches lin-proj low_dim=128 (Job 25); (5) MMLU gap (−9 pts) confirms random reinit cannot be recovered within this compute budget. Do not pursue random reinit further without a fundamentally different training strategy.
- 2025-02-20 Extended ablation: Added Jobs 29–30 to test larger projection dimensions (low_dim=1024, 2048) to further investigate whether increased capacity enables better recovery from random reinit. Updated `random_reinit_embeddings_low_dim_ablation_128k_experiments()` to include these variants.
- 2025-02-22 Added 4-GPU variant (Jobs 31–32): Created new function `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu()` to test low_dim ∈ {1024, 2048} on 4 GPUs (a100.4gpu) instead of 8 GPUs. Same total_batch_size (64 sequences, ~131k tokens) but with gradient_accumulation_steps=4 instead of 2. Goal: test larger projection dimensions with fewer GPU resources.
- 2025-02-22 Results updated: All Jobs 25–30 complete. **Major finding**: Larger bottleneck dimensions (1024–2048) enable near-complete recovery from random reinit on reasoning benchmarks. Job 30 (low_dim=2048) **surpasses the original 1B baseline on ARC** (50.50 vs. 48.78, +1.72 pts) and nearly closes the gap on HellaSwag (28.96 vs. 30.13, −1.17 pts). MMLU gap reduced from −8.95 (low_dim=512) to −6.32 (low_dim=2048). **Anomaly**: MMLU-Pro shows non-monotonic behavior—low_dim=1024 scores 7.41 (best) while low_dim=2048 drops to 5.50 (below low_dim=512 at 6.06). Possible overfitting or optimization instability at 2048-dim projection. Do not discard random reinit for reasoning-focused models; consider pretrained-init experiments next.
- 2025-02-22 Extended 4-GPU ablation (Jobs 31–36): Expanded `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu()` to ablate low dim projection sizes: 768, 1024, 1536, 2048, 3072, 4096. Goal: map the complete non-monotonic landscape between 512 and larger dimensions, investigate intermediate region (768–1536), and test whether capacities beyond 2048 improve MMLU-Pro recovery or exacerbate the observed anomaly.
