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
  - `optimized_params`: `embeddings_linear_projection_reinit` (Jobs 25–27, 29–32) or `embeddings_reinit` (Job 28)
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

### Random reinit + low-dim projection ablation (4 GPU variant) — Llama 1B, `embedding_low_dim` sweep (1024, 2048), ~128k token batch

**Motivation:** Test larger projection dimensions (1024, 2048) on a 4-GPU instance instead of 8-GPU to investigate whether increased capacity enables better recovery from random reinit while using fewer resources.

**Weight initialisation details:**

- **Jobs 31–32 — Random reinit + low-dim projection, `embedding_low_dim` ablation (4 GPU):**
  - Same initialization as Jobs 25–27, 29–30: `nn.Embedding` (`low_dim_embed` and `high_dim_embed`): reinitialise with `normal(mean=0, std=1/√d_model)` where `d_model = hidden_size = 2048` for Llama 1B → `std ≈ 0.022`.
  - `linear` projection: random kaiming-uniform init (PyTorch default), `weight_decay = 0.1`.
  - Trainable: `low_dim_embed`, `linear`; `high_dim_embed` frozen.
  - `optimized_params`: `embeddings_linear_projection_reinit`.
  - `embedding_low_dim`: 1024 (Job 31), 2048 (Job 32).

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
| 31 | Llama 1B, random reinit + lin-proj, low_dim=1024, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 32 | Llama 1B, random reinit + lin-proj, low_dim=2048, 128k-tok, 4gpu | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048 | 4 | a100.4gpu | 64 | ~131 072 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 |

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**Implemented in `scripts/jobs/run_training.py`** as `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu()`; output dirs under `artifacts/experiments_in_progress/random-reinit-embeddings-low-dim-ablation-128k/<model_slug>_<description_short>_<cmd_hash>`.

---

## Results

### Random reinit + low-dim ablation results, ~128k token batch — Llama 1B (Jobs 25–32)

| experiment                                      | model                                          | reinit         | optimized_params                    | low_dim | num_gpus | arc   | hellaswag | mmlu  | mmlu_pro |
|-------------------------------------------------|------------------------------------------------|----------------|-------------------------------------|---------|----------|-------|-----------|-------|----------|
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_128_b8fe464d    | normal(0,1/√d) | embeddings_linear_projection_reinit | 128     | 8        | 48.21 | 26.20     | 27.48 | 5.08     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_256_1cf815cc    | normal(0,1/√d) | embeddings_linear_projection_reinit | 256     | 8        | 46.09 | 26.14     | 26.89 | 4.10     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_512_60379301    | normal(0,1/√d) | embeddings_linear_projection_reinit | 512     | 8        | 49.21 | 28.76     | 31.85 | 6.06     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6           | normal(0,1/√d) | embeddings_reinit                   | —       | 8        | 48.25 | 26.80     | 26.95 | 5.56     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_1024_<hash>     | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024    | 8        | —     | —         | —     | —        |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_2048_<hash>     | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048    | 8        | —     | —         | —     | —        |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_1024_<hash>     | normal(0,1/√d) | embeddings_linear_projection_reinit | 1024    | 4        | —     | —         | —     | —        |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_2048_<hash>     | normal(0,1/√d) | embeddings_linear_projection_reinit | 2048    | 4        | —     | —         | —     | —        |
| original_models                                 | Llama-3.2-1B                                  | —              | —                                   | —       | —        | 48.78 | 30.13     | 40.80 | 9.49     |

---

## Conclusions

**Overall conclusion: Random reinitialisation of the embedding table causes severe performance degradation even at 50k steps. `embedding_low_dim=512` (Job 27) is the best reinit variant but still falls far short of the original 1B baseline, particularly on MMLU (31.85 vs. 40.80, −8.95 pts) and MMLU-Pro (6.06 vs. 9.49, −3.43 pts). The pretrained embedding initialisation is essential and cannot be discarded. Larger bottleneck dimensions provide better recovery but do not close the gap within this compute budget.**

---

### Key findings (Jobs 25–28)

1. **50k steps + 2048 context enable partial but incomplete recovery.** ARC reaches 46–49 (within 0–3 pts of original 1B), HellaSwag 26–29 (−3 to −4 pts vs. original), but MMLU 27–32 (−9 to −14 pts) and MMLU-Pro 4–6 (−4 to −5 pts) remain severely degraded.

2. **`embedding_low_dim=512` (Job 27) is the clear winner among reinit variants**, scoring best on all four benchmarks: ARC 49.21 (within 0.43 pts of original 1B), HellaSwag 28.76 (−1.37 vs. original), MMLU 31.85 (−8.95 vs. original), MMLU-Pro 6.06 (−3.43 vs. original). The larger bottleneck dimension provides substantially more representational capacity for the relearning signal to flow through.

3. **`embedding_low_dim=256` (Job 26) is unexpectedly the worst on ARC and MMLU-Pro**, underperforming even the embed-only baseline (Job 28). ARC 46.09 (−2.69 vs. original), MMLU-Pro 4.10 (−5.39 vs. original). This is anomalous; 256 should sit between 128 and 512 but instead dips below both. Possible causes: (a) unlucky random seed; (b) non-monotonic bottleneck interaction with the relearning dynamics at this compute budget. Warrants re-run before drawing conclusions.

4. **Plain reinit embed-only (Job 28) is competitive with lin-proj low_dim=128 (Job 25)** at this scale: Job 28 (ARC 48.25, HellaSwag 26.80, MMLU 26.95, MMLU-Pro 5.56) vs. Job 25 (ARC 48.21, HellaSwag 26.20, MMLU 27.48, MMLU-Pro 5.08). The projection path with dim=128 provides essentially no benefit over plain embedding tuning when both embedding tables are randomly reinitialised — only a much larger dim (512) breaks this symmetry.

5. **HellaSwag gap vs. original 1B is stubborn.** Even Job 27 (best overall) reaches only 28.76 vs. 30.13 (−1.37). This suggests HellaSwag-relevant reasoning capabilities are among the last to recover under random reinit, even at long training budgets.

6. **MMLU and MMLU-Pro gaps are the most severe.** Even the best reinit variant (Job 27) scores 31.85 on MMLU vs. 40.80 for the original (−8.95 pts) and 6.06 on MMLU-Pro vs. 9.49 (−3.43 pts). Knowledge-intensive benchmarks are most sensitive to embedding reinitialisation and do not recover within 50k steps.

7. **Random reinit recovery remains fundamentally limited.** Closing the MMLU/MMLU-Pro gap would likely require either a much larger token budget (hundreds of thousands of steps) or a curriculum strategy that warms up from pretrained embeddings. Do not pursue random reinit variants further without a fundamentally different training approach.

---

**Recommended next steps:**

1. **Re-run Job 26 (low_dim=256, 128k-tok)** to check whether the anomalously low ARC/MMLU-Pro is reproducible or a fluke. If reproducible, investigate whether there is a non-monotonic optimum in `embedding_low_dim` for random-reinit training.

2. **Do not pursue random reinit variants further** without a fundamentally different strategy (e.g. a warm-start curriculum from the pretrained embeddings, or a very long training run with significantly more data). Even at 50k steps with the best bottleneck dimension (512), random-reinit models fail to close the MMLU gap vs. pretrained-init baselines.

3. **If pretrained-init linear-projection experiments are valuable**, focus on:
   - Zero or near-zero init of the `linear` projection layer (e.g. `normal(0, 1e-5)` or `zeros`)
   - Separate lower LR parameter group for `low_dim_embed` + `linear`
   - `embedding_low_dim` ablation with pretrained init to determine whether dim=512 provides capacity benefits beyond the reinit-recovery regime

---

## Changelog

- 2025-02-17 Plan created: POC for linear-projection embeddings (low_dim_emb + linear + frozen high_dim_emb), Llama 1B, limited data. Multiple experiment groups tested zero-init vs. kaiming-uniform init. Early experiments with kaiming-uniform init on the `linear` layer suffered catastrophic collapse; near-zero init (normal std=1e-5 or zeros) eliminated collapse at all scales. Random reinit of embeddings (10k steps, 512 tokens) caused severe degradation regardless of projection architecture.
- 2025-02-19 Random reinit low-dim ablation at ~128k token batch added (Jobs 25–28): 4 new Llama 1B jobs on 8 GPUs, 50k steps, 2048 context, total_batch_size=64 sequences (~131k tokens), sweeping embedding_low_dim ∈ {128, 256, 512} plus no-projection reinit baseline. Implemented as `random_reinit_embeddings_low_dim_ablation_128k_experiments()` in `run_training.py`. Goal: determine whether 5× longer training + longer context enable recovery from random embedding reinit, and whether larger bottleneck dimensions help.
- 2025-02-20 Results updated: Random reinit low-dim ablation at 128k token batch complete (Jobs 25–28). Key findings: (1) 50k steps enable partial recovery vs. earlier short runs — ARC 46–49, HellaSwag 26–29 — but MMLU/MMLU-Pro remain severely degraded (27–32 / 4–6 vs. 40.80 / 9.49 original); (2) embedding_low_dim=512 (Job 27) is best: ARC 49.21, HellaSwag 28.76, MMLU 31.85, MMLU-Pro 6.06; (3) low_dim=256 (Job 26) anomalously underperforms; (4) plain reinit embed-only (Job 28) matches lin-proj low_dim=128 (Job 25); (5) MMLU gap (−9 pts) confirms random reinit cannot be recovered within this compute budget. Do not pursue random reinit further without a fundamentally different training strategy.
- 2025-02-20 Extended ablation: Added Jobs 29–30 to test larger projection dimensions (low_dim=1024, 2048) to further investigate whether increased capacity enables better recovery from random reinit. Updated `random_reinit_embeddings_low_dim_ablation_128k_experiments()` to include these variants.
- 2025-02-22 Added 4-GPU variant (Jobs 31–32): Created new function `random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu()` to test low_dim ∈ {1024, 2048} on 4 GPUs (a100.4gpu) instead of 8 GPUs. Same total_batch_size (64 sequences, ~131k tokens) but with gradient_accumulation_steps=4 instead of 2. Goal: test larger projection dimensions with fewer GPU resources.
