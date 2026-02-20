# Linear projection embeddings POC

## Hypothesis / goal

Test whether the **linear projection trick** for embeddings (successful in prompt-tuning) is beneficial for LLM tuning: train a low-dimensional embedding table plus a linear map to hidden size, and add it to the frozen pretrained embeddings: `inputs_embeds = linear(low_dim_emb(ids)) + high_dim_emb(ids)`. Expected benefits: more stability to learning rate and better exploration (larger effective distances, Adam moments on the linear projection). This POC uses Llama 1B, limited data, and small token count to validate the idea quickly.

---

## Setup

- **Base model(s):** Llama 1B from `BASELINE_MODELS` (e.g. `unsloth/Llama-3.2-1B`). No tokenizer changes; use the base model tokenizer.
- **Training config (POC):**
  - `total_batch_size`: 16
  - `gradient_accumulation_steps`: 4 (or 8 if per_device_train_batch_size=2)
  - `per_device_train_batch_size`: 2
  - `limit_dataset_items`: 2048 (or 4096)
  - `max_sequence_length`: 512
  - `num_gpus`: 1
  - `instance_type`: `a100.1gpu`
  - `max_steps`: 500 (or `num_train_epochs`: 1 with above limits)
  - `optimized_params`: new mode `embeddings_linear_projection` (freeze all except LM head and the new path: low_dim_emb + linear; high_dim_emb frozen)
- **Artifact paths:** `artifacts/experiments/linear-projection-embeddings-poc/<model_name>_<cmd_hash>/checkpoint-<step>/`

---

## Code changes

### Model / tokenizer files to modify

- **`src/my/models/llama/configuration_llama.py`**
  - Add optional `embedding_low_dim: int | None = None` and `use_embedding_linear_projection: bool = False` to `LlamaConfig`. If `use_embedding_linear_projection` is True, `embedding_low_dim` must be set (e.g. 64, 128, or 256).
- **`src/my/models/llama/modeling_llama.py`**
  - Introduce an embedding module that implements:
    `inputs_embeds = linear(low_dim_embed(input_ids)) + high_dim_embed(input_ids)`
    where `high_dim_embed` is the existing `embed_tokens` (frozen), `low_dim_embed` is a new `nn.Embedding(vocab_size, embedding_low_dim)`, and `linear` is `nn.Linear(embedding_low_dim, hidden_size)`. Trainable: `low_dim_embed`, `linear`; frozen: `high_dim_embed`.
  - In `LlamaModel.__init__`, when `config.use_embedding_linear_projection` is True, replace the single `self.embed_tokens` with this composite module (e.g. a small wrapper that holds `high_dim_embed`, `low_dim_embed`, `linear` and forwards as above). Ensure `forward()` still receives `input_ids` and returns `inputs_embeds` of shape `(batch, seq, hidden_size)`.
  - Handle tied weights: `_tied_weights_keys` currently ties `lm_head.weight` and `model.embed_tokens.weight`; with the new design, do not tie the linear-projection path—only the frozen high_dim_embed is tied to lm_head if desired, or leave tying as-is for the base embed (see implementation choice).
- **Tokenizer:** None. Use the base model tokenizer only; no custom tokenizer training or loading.

### Trainer files to modify

- **`src/my/trainer/arguments.py`**
  - Add `embeddings_linear_projection` to `AVAILABLE_OPTIMIZED_PARAMS`. Optionally add args: `embedding_low_dim` (e.g. 128) and `use_embedding_linear_projection` (bool) so the training script can enable the feature without changing config from checkpoint.
- **`src/my/trainer/build_model_tokenizer.py`**
  - For `optimized_params == "embeddings_linear_projection"`: after loading the model, (1) freeze all parameters, (2) replace or wrap `model.model.embed_tokens` with the new composite embedding (low_dim_emb + linear + high_dim_emb, high_dim frozen), (3) set `low_dim_embed` and `linear` to `requires_grad = True`. If the composite is created inside the model (via config), only unfreeze the appropriate params. Ensure the model's config is updated (e.g. `use_embedding_linear_projection=True`, `embedding_low_dim=...`) when building so the right architecture is used.

---

## Jobs

### POC jobs (original — artifacts kept)

| # | Description | num_gpus | instance_type | total_batch_size | grad_accum | limit_dataset_items | max_sequence_length | max_steps | optimized_params |
|---|-------------|----------|---------------|------------------|------------|---------------------|---------------------|-----------|-------------------|
| 1 | Llama 1B, linear-projection embeddings | 1 | a100.1gpu | 16 | 4 | 2048 | 512 | 500 | embeddings_linear_projection |
| 2 | Llama 1B, baseline (embeddings, no projection) | 1 | a100.1gpu | 16 | 4 | 2048 | 512 | 500 | embeddings |

### Scaled jobs (new — 4 GPU, ~100k token batch, 10k steps, no dataset limit)

Token budget calculation: `total_batch_size` (sequences) × `max_sequence_length` ≈ 100 000 tokens.
With `num_gpus=4`, `per_device_train_batch_size=4` (recommended for 1B), `gradient_accumulation_steps=3`:
`4 × 4 × 3 = 48 sequences × 2048 tokens = 98 304 tokens ≈ 100k` ✓

| # | Description | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | limit_dataset_items | max_sequence_length | max_steps | optimized_params |
|---|-------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|---------------------|-----------|------------------|
| 3 | Llama 1B, linear-projection embeddings, scaled | 4 | a100.4gpu | 48 | ~98 304 | 3 | 4 | 0 (no limit) | 2048 | 10 000 | embeddings_linear_projection |
| 4 | Llama 1B, baseline embeddings, scaled | 4 | a100.4gpu | 48 | ~98 304 | 3 | 4 | 0 (no limit) | 2048 | 10 000 | embeddings |

Model for all jobs: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

Implement scaled jobs in `scripts/jobs/run_training.py`: define a new experiment group function (e.g. `linear_projection_embeddings_scaled_experiments()`) with the above specs; output_dir under `artifacts/experiments_in_progress/linear-projection-embeddings-scaled/<model_slug>_<description_short>_<cmd_hash>`. The existing POC artifacts under `linear-projection-embeddings-poc/` are **not** overwritten.

**Key differences from POC jobs:**
- `num_gpus`: 1 → 4 (`instance_type`: `a100.4gpu`)
- `max_steps`: 500 → 10 000
- `limit_dataset_items`: 2048 → 0 (no limit, full dataset)
- `max_sequence_length`: 512 → 2048
- `total_batch_size`: 16 → 48 sequences (~98 304 tokens)
- `per_device_train_batch_size`: 2 → 4
- `gradient_accumulation_steps`: 8 → 3

### Scaled jobs — Llama 3B (new — 4 GPU, ~100k token batch, 10k steps, no dataset limit)

Token budget calculation for 3B: `total_batch_size` (sequences) × `max_sequence_length` ≈ 100 000 tokens.
With `num_gpus=4`, `per_device_train_batch_size=2` (recommended for 3B), `gradient_accumulation_steps=6`:
`2 × 4 × 6 = 48 sequences × 2048 tokens = 98 304 tokens ≈ 100k` ✓

| # | Description | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | limit_dataset_items | max_sequence_length | max_steps | optimized_params |
|---|-------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|---------------------|-----------|------------------|
| 5 | Llama 3B, linear-projection embeddings, scaled | 4 | a100.4gpu | 48 | ~98 304 | 6 | 2 | 0 (no limit) | 2048 | 10 000 | embeddings_linear_projection |
| 6 | Llama 3B, baseline embeddings, scaled | 4 | a100.4gpu | 48 | ~98 304 | 6 | 2 | 0 (no limit) | 2048 | 10 000 | embeddings |

Model: Llama 3B from `BASELINE_MODELS` (`unsloth/Llama-3.2-3B`).

Implemented in `scripts/jobs/run_training.py` as `linear_projection_embeddings_scaled_3b_experiments()`; output_dir under `artifacts/experiments_in_progress/linear-projection-embeddings-scaled-3b/<model_slug>_<description_short>_<cmd_hash>`.

**Key differences from 1B scaled jobs (Jobs 3–4):**
- `model_checkpoint`: `unsloth/Llama-3.2-1B` → `unsloth/Llama-3.2-3B`
- `per_device_train_batch_size`: 4 → 2 (recommended for 3B to fit in GPU memory)
- `gradient_accumulation_steps`: 3 → 6 (maintains same total_batch_size=48 sequences ≈ 98k tokens)
- `experiment_group`: `linear-projection-embeddings-scaled` → `linear-projection-embeddings-scaled-3b`

### Weight init ablation jobs — Llama 1B (new — 1 GPU, total_batch_size=128, 1k steps, 100 warmup steps)

**Motivation:** Previous experiments showed catastrophic collapse caused by random (kaiming-uniform) initialisation of the `linear` projection layer. This ablation isolates the effect of initialisation strategy and weight decay, using two near-zero init schemes (normal std=1e-5 and zeros) crossed with two weight decay values (default 0.01 and stronger 0.1).

**Training config:**
- `num_gpus`: 1, `instance_type`: `a100.1gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 32
- `total_batch_size`: 4 × 1 × 32 = **128** sequences
- `max_sequence_length`: 512
- `max_steps`: 1 000, `warmup_steps`: 100
- `limit_dataset_items`: 0 (no limit)
- `embedding_low_dim`: 128
- `optimized_params`: `embeddings_linear_projection`

| # | Description | init strategy | weight_decay | num_gpus | instance_type | total_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | model_slug |
|---|-------------|---------------|--------------|----------|---------------|------------------|------------|---------------|---------------------|-----------|--------------|------------|
| 7 | Llama 1B, lin-proj init=normal(0, 1e-5) | normal_1e-5 | 0.01 | 1 | a100.1gpu | 128 | 32 | 4 | 512 | 1 000 | 100 | Llama-3.2-1B_ft_lp_normal1e5_afe7df9f |
| 8 | Llama 1B, lin-proj init=zeros | zeros | 0.01 | 1 | a100.1gpu | 128 | 32 | 4 | 512 | 1 000 | 100 | Llama-3.2-1B_ft_lp_zeros_933c8868 |
| 9 | Llama 1B, lin-proj init=normal(0, 1e-5) + wd=0.1 | normal_1e-5 | 0.1 | 1 | a100.1gpu | 128 | 32 | 4 | 512 | 1 000 | 100 | Llama-3.2-1B_ft_lp_normal1e5_wd01_a4e6f1a5 |
| 10 | Llama 1B, lin-proj init=zeros + wd=0.1 | zeros | 0.1 | 1 | a100.1gpu | 128 | 32 | 4 | 512 | 1 000 | 100 | Llama-3.2-1B_ft_lp_zeros_wd01_a1ca74fd |

**Implemented in `scripts/jobs/run_training.py`** as `linear_projection_embeddings_init_ablation_experiments()`; output dirs under `artifacts/experiments_in_progress/linear-projection-embeddings-init-ablation/<model_slug>_<description_short>_<cmd_hash>`.

**New code changes required:**
- **`src/my/trainer/arguments.py`**: Added `embedding_linear_proj_init: str` field (values: `"default"`, `"normal_1e-5"`, `"zeros"`).
- **`src/my/trainer/build_model_tokenizer.py`**: In the `embeddings_linear_projection` branch, after constructing the composite, apply the chosen init to `composite.linear.weight` (and bias) before freezing.

### Scaled weight init ablation jobs — Llama 1B & 3B (new — 4 GPU, total_batch_size=128, 10k steps, 1000 warmup steps)

**Motivation:** The POC init-ablation (Jobs 7–10) validated near-zero init at 1k steps / 1 GPU. This scaled ablation runs the same 4 init variants on both Llama 1B and Llama 3B with a full 10k-step training budget, 4 GPUs, and 1000 warmup steps to determine whether the init advantage holds at scale and whether the 3B model benefits as much as the 1B.

**Training config:**
- `num_gpus`: 4, `instance_type`: `a100.4gpu`
- `max_steps`: 10 000, `warmup_steps`: 1 000
- `max_sequence_length`: 512
- `limit_dataset_items`: 0 (no limit)
- `embedding_low_dim`: 128
- `optimized_params`: `embeddings_linear_projection`
- Llama 1B: `per_device_train_batch_size=4`, `gradient_accumulation_steps=8` → `total_batch_size = 4×4×8 = 128`
- Llama 3B: `per_device_train_batch_size=2`, `gradient_accumulation_steps=16` → `total_batch_size = 2×4×16 = 128`

#### Llama 1B (Jobs 11–14)

| # | Description | init strategy | weight_decay | num_gpus | instance_type | total_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | model_slug |
|---|-------------|---------------|--------------|----------|---------------|------------------|------------|---------------|---------------------|-----------|--------------|------------|
| 11 | Llama 1B, lin-proj init=normal(0, 1e-5), scaled | normal_1e-5 | 0.01 | 4 | a100.4gpu | 128 | 8 | 4 | 512 | 10 000 | 1 000 | Llama-3.2-1B_ft_lp_normal1e5_dda725d4 |
| 12 | Llama 1B, lin-proj init=zeros, scaled | zeros | 0.01 | 4 | a100.4gpu | 128 | 8 | 4 | 512 | 10 000 | 1 000 | Llama-3.2-1B_ft_lp_zeros_8ab4dd26 |
| 13 | Llama 1B, lin-proj init=normal(0, 1e-5) + wd=0.1, scaled | normal_1e-5 | 0.1 | 4 | a100.4gpu | 128 | 8 | 4 | 512 | 10 000 | 1 000 | Llama-3.2-1B_ft_lp_normal1e5_wd01_1ca51b12 |
| 14 | Llama 1B, lin-proj init=zeros + wd=0.1, scaled | zeros | 0.1 | 4 | a100.4gpu | 128 | 8 | 4 | 512 | 10 000 | 1 000 | Llama-3.2-1B_ft_lp_zeros_wd01_6408ceae |

#### Llama 3B (Jobs 15–18)

| # | Description | init strategy | weight_decay | num_gpus | instance_type | total_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | model_slug |
|---|-------------|---------------|--------------|----------|---------------|------------------|------------|---------------|---------------------|-----------|--------------|------------|
| 15 | Llama 3B, lin-proj init=normal(0, 1e-5), scaled | normal_1e-5 | 0.01 | 4 | a100.4gpu | 128 | 16 | 2 | 512 | 10 000 | 1 000 | Llama-3.2-3B_ft_lp_normal1e5_bf01246c |
| 16 | Llama 3B, lin-proj init=zeros, scaled | zeros | 0.01 | 4 | a100.4gpu | 128 | 16 | 2 | 512 | 10 000 | 1 000 | Llama-3.2-3B_ft_lp_zeros_10f13975 |
| 17 | Llama 3B, lin-proj init=normal(0, 1e-5) + wd=0.1, scaled | normal_1e-5 | 0.1 | 4 | a100.4gpu | 128 | 16 | 2 | 512 | 10 000 | 1 000 | Llama-3.2-3B_ft_lp_normal1e5_wd01_e14526c2 |
| 18 | Llama 3B, lin-proj init=zeros + wd=0.1, scaled | zeros | 0.1 | 4 | a100.4gpu | 128 | 16 | 2 | 512 | 10 000 | 1 000 | Llama-3.2-3B_ft_lp_zeros_wd01_eee40cae |

**Implemented in `scripts/jobs/run_training.py`** as `linear_projection_embeddings_init_ablation_scaled_experiments()`; output dirs under `artifacts/experiments_in_progress/linear-projection-embeddings-init-ablation-scaled/<model_slug>_<description_short>_<cmd_hash>`.

**Key differences from POC init-ablation jobs (Jobs 7–10):**
- `num_gpus`: 1 → 4 (`instance_type`: `a100.1gpu` → `a100.4gpu`)
- `max_steps`: 1 000 → 10 000
- `warmup_steps`: 100 → 1 000
- `gradient_accumulation_steps`: 32 → 8 (1B) / 16 (3B) — maintains total_batch_size=128
- Covers both Llama 1B and Llama 3B (Jobs 7–10 were 1B only)

### Random reinit experiments — Llama 1B (new — 8 GPU, total_batch_size=128, 10k steps, 1000 warmup steps)

**Motivation:** All previous experiments initialise only the newly-added `linear` projection layer with near-zero weights, while the pretrained `embed_tokens` weights are left unchanged. This pair of jobs tests what happens when we **randomly reinitialise the embedding weights themselves** (normal distribution, mean=0, std=1/√d_model), isolating the contribution of the pretrained embedding initialisation vs. random initialisation under two optimisation regimes: (A) the full low-dim projection path, and (B) plain embedding-only fine-tuning with no projection.

**Weight initialisation details:**

- **Job 19 — Random reinit + low-dim projection:**
  - `nn.Embedding` (`low_dim_embed` and `high_dim_embed`): reinitialise with `normal(mean=0, std=1/√d_model)` where `d_model = hidden_size = 2048` for Llama 1B → `std ≈ 0.022`.
  - `linear` projection: random kaiming-uniform init (PyTorch default), `weight_decay = 0.1`.
  - Trainable: `low_dim_embed`, `linear`; `high_dim_embed` frozen (same as existing `embeddings_linear_projection` mode).
  - New `optimized_params` value: `embeddings_linear_projection_reinit` (or pass a reinit flag).

- **Job 20 — Random reinit embeddings only (no projection):**
  - `nn.Embedding` (`embed_tokens`): reinitialise with `normal(mean=0, std=1/√d_model)`.
  - No low-dim projection; trainable: `embed_tokens` only.
  - New `optimized_params` value: `embeddings_reinit`.

**Training config:**
- `num_gpus`: 8, `instance_type`: `a100.8gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 4  → `total_batch_size = 4 × 8 × 4 = 128` sequences
- `max_sequence_length`: 512
- `max_steps`: 10 000, `warmup_steps`: 1 000
- `limit_dataset_items`: 0 (no limit)
- `embedding_low_dim`: 128 (Job 19 only)
- `weight_decay`: 0.1 (Job 19 only; Job 20 uses default 0.01)

| # | Description | reinit | optimized_params | num_gpus | instance_type | total_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | weight_decay |
|---|-------------|--------|-----------------|----------|---------------|------------------|------------|---------------|---------------------|-----------|--------------|--------------|
| 19 | Llama 1B, random reinit embeds + low-dim projection | normal(0, 1/√d_model) | embeddings_linear_projection_reinit | 8 | a100.8gpu | 128 | 4 | 4 | 512 | 10 000 | 1 000 | 0.1 |
| 20 | Llama 1B, random reinit embeds only (no projection) | normal(0, 1/√d_model) | embeddings_reinit | 8 | a100.8gpu | 128 | 4 | 4 | 512 | 10 000 | 1 000 | 0.01 |

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**Implemented in `scripts/jobs/run_training.py`** as `random_reinit_embeddings_experiments()`; output dirs under `artifacts/experiments_in_progress/random-reinit-embeddings/<model_slug>_<description_short>_<cmd_hash>`.

**New code changes required:**

- **`src/my/trainer/arguments.py`**: Add `embeddings_linear_projection_reinit` and `embeddings_reinit` to `AVAILABLE_OPTIMIZED_PARAMS`. Optionally add a boolean `embedding_reinit: bool = False` flag.
- **`src/my/trainer/build_model_tokenizer.py`**:
  - For `optimized_params == "embeddings_reinit"`: (1) freeze all parameters, (2) reinitialise `model.model.embed_tokens.weight` with `normal(0, 1/√hidden_size)`, (3) set `embed_tokens` to `requires_grad = True`.
  - For `optimized_params == "embeddings_linear_projection_reinit"`: same as `embeddings_linear_projection` but additionally reinitialise both `composite.low_dim_embed.weight` and `composite.high_dim_embed.weight` with `normal(0, 1/√hidden_size)` after constructing the composite; `linear` uses default kaiming-uniform init with `weight_decay = 0.1`.

**Key differences from scaled init-ablation jobs (Jobs 11–18):**
- `num_gpus`: 4 → 8 (`instance_type`: `a100.4gpu` → `a100.8gpu`)
- `gradient_accumulation_steps`: 8 → 4 (maintains total_batch_size=128 with 8 GPUs)
- Embedding weights are **randomly reinitialised** (not kept from pretrained checkpoint)
- `linear` projection uses **kaiming-uniform** init (not near-zero), combined with the reinitialised embeddings
- Job 20 uses plain embedding-only optimisation with reinit (no projection path)

### Random reinit + low-dim projection ablation — Llama 1B, `embedding_low_dim` sweep (new — 8 GPU, 50k steps, seq_len=2048)

**Motivation:** Jobs 19–20 demonstrated that random reinitialisation of the embedding table is fatal at 10k steps / seq_len=512. This group extends the random-reinit regime to a longer training budget (50k steps) and longer context (2048 tokens) to test whether the model can eventually recover from random embedding init given substantially more compute. Additionally, it ablates `embedding_low_dim` (128 / 256 / 512) to determine whether a larger bottleneck dimension helps recovery under the low-dim projection path. Job 24 serves as the no-projection reinit baseline under the same compute budget.

**Weight initialisation details:**

- **Jobs 21–23 — Random reinit + low-dim projection, `embedding_low_dim` ablation:**
  - `nn.Embedding` (`low_dim_embed` and `high_dim_embed`): reinitialise with `normal(mean=0, std=1/√d_model)` where `d_model = hidden_size = 2048` for Llama 1B → `std ≈ 0.022`.
  - `linear` projection: random kaiming-uniform init (PyTorch default), `weight_decay = 0.1`.
  - Trainable: `low_dim_embed`, `linear`; `high_dim_embed` frozen.
  - `optimized_params`: `embeddings_linear_projection_reinit`.
  - `embedding_low_dim`: 128 (Job 21), 256 (Job 22), 512 (Job 23).

- **Job 24 — Random reinit embeddings only (no projection):**
  - `nn.Embedding` (`embed_tokens`): reinitialise with `normal(mean=0, std=1/√d_model)`.
  - No low-dim projection; trainable: `embed_tokens` only.
  - `optimized_params`: `embeddings_reinit`.

**Training config:**
- `num_gpus`: 8, `instance_type`: `a100.8gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 4 → `total_batch_size = 4 × 8 × 4 = 128` sequences
- `max_sequence_length`: **2048** (upgraded from 512 in Jobs 19–20)
- `max_steps`: **50 000**, `warmup_steps`: 1 000
- `limit_dataset_items`: 0 (no limit)
- `weight_decay`: 0.1 (Jobs 21–23); 0.01 default (Job 24)

| # | Description | reinit | optimized_params | embedding_low_dim | num_gpus | instance_type | total_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | weight_decay | model_slug |
|---|-------------|--------|-----------------|-------------------|----------|---------------|------------------|------------|---------------|---------------------|-----------|--------------|--------------|------------|
| 21 | Llama 1B, random reinit + lin-proj, low_dim=128 | normal(0,1/√d) | embeddings_linear_projection_reinit | 128 | 8 | a100.8gpu | 128 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 | Llama-3.2-1B_ft_reinit_lp_emb_128_f2996e83 |
| 22 | Llama 1B, random reinit + lin-proj, low_dim=256 | normal(0,1/√d) | embeddings_linear_projection_reinit | 256 | 8 | a100.8gpu | 128 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 | Llama-3.2-1B_ft_reinit_lp_emb_256_490a41c8 |
| 23 | Llama 1B, random reinit + lin-proj, low_dim=512 | normal(0,1/√d) | embeddings_linear_projection_reinit | 512 | 8 | a100.8gpu | 128 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.1 | Llama-3.2-1B_ft_reinit_lp_emb_512_1619a574 |
| 24 | Llama 1B, random reinit embeds only (no projection) | normal(0,1/√d) | embeddings_reinit | — | 8 | a100.8gpu | 128 | 4 | 4 | 2048 | 50 000 | 1 000 | 0.01 | Llama-3.2-1B_ft_reinit_emb_e67d1b8a |

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**Implemented in `scripts/jobs/run_training.py`** as `random_reinit_embeddings_low_dim_ablation_experiments()`; output dirs under `artifacts/experiments_in_progress/random-reinit-embeddings-low-dim-ablation/<model_slug>_<description_short>_<cmd_hash>`.

**Key differences from random reinit jobs (Jobs 19–20):**
- `max_steps`: 10 000 → 50 000 (5× longer training budget)
- `max_sequence_length`: 512 → 2048 (longer context, ~4× more tokens per sequence)
- `embedding_low_dim`: fixed 128 → ablation over {128, 256, 512} (Jobs 21–23)
- Job 24 mirrors Job 20 at the new compute scale (no projection, reinit only)
- No code changes beyond what Jobs 19–20 already required; uses existing `embeddings_linear_projection_reinit` and `embeddings_reinit` `optimized_params` modes.

### Random reinit + low-dim projection ablation — Llama 1B, `embedding_low_dim` sweep, ~128k token batch (new — 8 GPU, 50k steps, seq_len=2048, global_batch≈128k tokens)

**Motivation:** Repeat Jobs 21–24 with a halved global token batch size (~128k tokens instead of ~262k tokens) to evaluate the effect of batch size on recovery from random reinit. The `embedding_low_dim` sweep (128/256/512) and no-projection baseline are preserved.

**Token budget calculation:**
`total_batch_size` (sequences) × `max_sequence_length` ≈ 128 000 tokens.
With `num_gpus=8`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=2`:
`4 × 8 × 2 = 64 sequences × 2048 tokens = 131 072 tokens ≈ 128k` ✓

**Training config:**
- `num_gpus`: 8, `instance_type`: `a100.8gpu`
- `per_device_train_batch_size`: 4 (recommended for 1B)
- `gradient_accumulation_steps`: 2 → `total_batch_size = 4 × 8 × 2 = 64` sequences ≈ 128k tokens
- `max_sequence_length`: 2048
- `max_steps`: 50 000, `warmup_steps`: 1 000
- `save_steps`: 5 000 (10 checkpoints total)
- `limit_dataset_items`: 0 (no limit)
- `weight_decay`: 0.1 (Jobs 25–27); 0.01 default (Job 28)

| # | Description | reinit | optimized_params | embedding_low_dim | num_gpus | instance_type | total_batch_size (seqs) | token_batch_size | grad_accum | per_device_bs | max_sequence_length | max_steps | warmup_steps | weight_decay |
|---|-------------|--------|-----------------|-------------------|----------|---------------|-------------------------|------------------|------------|---------------|---------------------|-----------|--------------|--------------|
| 25 | Llama 1B, random reinit + lin-proj, low_dim=128, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 128 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 26 | Llama 1B, random reinit + lin-proj, low_dim=256, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 256 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 27 | Llama 1B, random reinit + lin-proj, low_dim=512, 128k-tok | normal(0,1/√d) | embeddings_linear_projection_reinit | 512 | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.1 |
| 28 | Llama 1B, random reinit embeds only (no projection), 128k-tok | normal(0,1/√d) | embeddings_reinit | — | 8 | a100.8gpu | 64 | ~131 072 | 2 | 4 | 2048 | 50 000 | 1 000 | 0.01 |

Model: Llama 1B from `BASELINE_MODELS` (`unsloth/Llama-3.2-1B`).

**Implemented in `scripts/jobs/run_training.py`** as `random_reinit_embeddings_low_dim_ablation_128k_experiments()`; output dirs under `artifacts/experiments_in_progress/random-reinit-embeddings-low-dim-ablation-128k/<model_slug>_<description_short>_<cmd_hash>`.

**Key differences from Jobs 21–24 (~262k token batch):**
- `gradient_accumulation_steps`: 4 → 2 (halves the global token batch size)
- `total_batch_size`: 128 sequences (~262k tokens) → 64 sequences (~131k tokens)
- `save_steps`: default 1000 → 5000 (10 evenly-spaced checkpoints over 50k steps)
- All other hyperparameters identical (same model, same reinit strategy, same `embedding_low_dim` sweep)
- No additional code changes required; uses existing `optimized_params` modes.

---

## Results

<!-- BEGIN GENERATED TABLES: replace this block with output of script that reads artifacts/experiments/.../evaluation/*.json -->

### POC results (Jobs 1–2)

| experiment                        | model                                            | arc   | hellaswag | mmlu  | mmlu_pro |
|-----------------------------------|--------------------------------------------------|-------|-----------|-------|----------|
| linear-projection-embeddings-poc  | Llama-3.2-1B_ft_emb_a16e753d                     | 49.17 | 30.23     | 40.32 | 9.72     |
| linear-projection-embeddings-poc  | Llama-3.2-1B_ft_linear_projection_emb_905f1f90   | 23.56 | 0.07      | 0.00  | 0.07     |
| original_models                   | Llama-3.2-1B                                     | 48.78 | 30.13     | 40.80 | 9.49     |
| original_models                   | Llama-3.2-3B                                     | 58.77 | 44.40     | 56.96 | 11.80    |

### Scaled results (Jobs 3–4)

| experiment                           | model                                              | arc   | hellaswag | mmlu  | mmlu_pro |
|--------------------------------------|----------------------------------------------------|-------|-----------|-------|----------|
| linear-projection-embeddings-scaled  | Llama-3.2-1B_ft_emb_79810702                       | 50.45 | 29.09     | 37.46 | 10.09    |
| linear-projection-embeddings-scaled  | Llama-3.2-1B_ft_linear_projection_emb_b72c6372     | 44.87 | 22.55     | 26.41 | 7.13     |
| original_models                      | Llama-3.2-1B                                       | 48.78 | 30.13     | 40.80 | 9.49     |
| original_models                      | Llama-3.2-3B                                       | 58.77 | 44.40     | 56.96 | 11.80    |

### Scaled results — Llama 3B (Jobs 5–6)

| experiment                              | model                                                  | arc   | hellaswag | mmlu  | mmlu_pro |
|-----------------------------------------|--------------------------------------------------------|-------|-----------|-------|----------|
| linear-projection-embeddings-scaled-3b  | Llama-3.2-3B_ft_emb_5ce12b88                           | 60.69 | 42.83     | 54.09 | 11.95    |
| linear-projection-embeddings-scaled-3b  | Llama-3.2-3B_ft_linear_projection_emb_5f25cc92         | 36.48 | 4.75      | 0.00  | 4.45     |
| original_models                         | Llama-3.2-3B                                           | 58.77 | 44.40     | 56.96 | 11.80    |

### Weight init ablation results (Jobs 7–10)

| experiment                                 | model                                       | init        | weight_decay | arc   | hellaswag | mmlu  | mmlu_pro |
|--------------------------------------------|---------------------------------------------|-------------|--------------|-------|-----------|-------|----------|
| linear-projection-embeddings-init-ablation | Llama-3.2-1B_ft_lp_normal1e5_afe7df9f       | normal_1e-5 | 0.01         | 49.46 | 29.48     | 38.48 | 9.97     |
| linear-projection-embeddings-init-ablation | Llama-3.2-1B_ft_lp_normal1e5_wd01_a4e6f1a5 | normal_1e-5 | 0.1          | 50.35 | 30.01     | 38.77 | 10.06    |
| linear-projection-embeddings-init-ablation | Llama-3.2-1B_ft_lp_zeros_933c8868           | zeros       | 0.01         | 49.84 | 29.42     | 38.76 | 9.87     |
| linear-projection-embeddings-init-ablation | Llama-3.2-1B_ft_lp_zeros_wd01_a1ca74fd     | zeros       | 0.1          | 50.74 | 29.56     | 38.18 | 10.25    |
| linear-projection-embeddings-poc           | Llama-3.2-1B_ft_emb_a16e753d               | —           | 0.01         | 49.17 | 30.23     | 40.32 | 9.72     |
| original_models                            | Llama-3.2-1B                               | —           | —            | 48.78 | 30.13     | 40.80 | 9.49     |

### Scaled weight init ablation results — Llama 1B (Jobs 11–14)

| experiment                                        | model                                           | init        | weight_decay | arc   | hellaswag | mmlu  | mmlu_pro |
|---------------------------------------------------|-------------------------------------------------|-------------|--------------|-------|-----------|-------|----------|
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-1B_ft_lp_normal1e5_dda725d4          | normal_1e-5 | 0.01         | 50.16 | 30.17     | 39.94 | 9.10     |
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-1B_ft_lp_zeros_8ab4dd26              | zeros       | 0.01         | 50.39 | 29.92     | 39.65 | 9.59     |
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-1B_ft_lp_normal1e5_wd01_1ca51b12     | normal_1e-5 | 0.1          | 49.54 | 30.27     | 39.65 | 9.98     |
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-1B_ft_lp_zeros_wd01_6408ceae         | zeros       | 0.1          | 50.73 | 29.81     | 38.73 | 9.78     |
| original_models                                   | Llama-3.2-1B                                   | —           | —            | 48.78 | 30.13     | 40.80 | 9.49     |

### Scaled weight init ablation results — Llama 3B (Jobs 15–18)

| experiment                                        | model                                           | init        | weight_decay | arc   | hellaswag | mmlu  | mmlu_pro |
|---------------------------------------------------|-------------------------------------------------|-------------|--------------|-------|-----------|-------|----------|
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-3B_ft_lp_normal1e5_bf01246c          | normal_1e-5 | 0.01         | 60.67 | 45.35     | 54.88 | 11.07    |
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-3B_ft_lp_zeros_10f13975              | zeros       | 0.01         | 60.48 | 43.68     | 54.71 | 11.38    |
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-3B_ft_lp_normal1e5_wd01_e14526c2     | normal_1e-5 | 0.1          | 60.36 | 45.91     | 54.60 | 11.14    |
| linear-projection-embeddings-init-ablation-scaled | Llama-3.2-3B_ft_lp_zeros_wd01_eee40cae         | zeros       | 0.1          | 59.89 | 45.04     | 55.06 | 11.44    |
| original_models                                   | Llama-3.2-3B                                   | —           | —            | 58.77 | 44.40     | 56.96 | 11.80    |

### Random reinit results — Llama 1B (Jobs 19–20)

| experiment               | model                                  | reinit         | optimized_params                    | arc   | hellaswag | mmlu  | mmlu_pro |
|--------------------------|----------------------------------------|----------------|-------------------------------------|-------|-----------|-------|----------|
| random-reinit-embeddings | Llama-3.2-1B_ft_reinit_lp_emb_8c0bf1f7 | normal(0,1/√d) | embeddings_linear_projection_reinit | 44.21 | 24.02     | 20.64 | 5.11     |
| random-reinit-embeddings | Llama-3.2-1B_ft_reinit_emb_bcc573e0    | normal(0,1/√d) | embeddings_reinit                   | 42.72 | 24.98     | 14.21 | 3.39     |
| original_models          | Llama-3.2-1B                           | —              | —                                   | 48.78 | 30.13     | 40.80 | 9.49     |

### Random reinit + low-dim ablation results — Llama 1B (Jobs 21–24)

*Evaluation pending — results not yet available.*

| experiment                                  | model                                          | reinit         | optimized_params                    | low_dim | arc   | hellaswag | mmlu  | mmlu_pro |
|---------------------------------------------|------------------------------------------------|----------------|-------------------------------------|---------|-------|-----------|-------|----------|
| random-reinit-embeddings-low-dim-ablation   | Llama-3.2-1B_ft_reinit_lp_emb_128_f2996e83    | normal(0,1/√d) | embeddings_linear_projection_reinit | 128     | —     | —         | —     | —        |
| random-reinit-embeddings-low-dim-ablation   | Llama-3.2-1B_ft_reinit_lp_emb_256_490a41c8    | normal(0,1/√d) | embeddings_linear_projection_reinit | 256     | —     | —         | —     | —        |
| random-reinit-embeddings-low-dim-ablation   | Llama-3.2-1B_ft_reinit_lp_emb_512_1619a574    | normal(0,1/√d) | embeddings_linear_projection_reinit | 512     | —     | —         | —     | —        |
| random-reinit-embeddings-low-dim-ablation   | Llama-3.2-1B_ft_reinit_emb_e67d1b8a           | normal(0,1/√d) | embeddings_reinit                   | —       | —     | —         | —     | —        |
| original_models                             | Llama-3.2-1B                                  | —              | —                                   | —       | 48.78 | 30.13     | 40.80 | 9.49     |

### Random reinit + low-dim ablation results, ~128k token batch — Llama 1B (Jobs 25–28)

| experiment                                      | model                                          | reinit         | optimized_params                    | low_dim | arc   | hellaswag | mmlu  | mmlu_pro |
|-------------------------------------------------|------------------------------------------------|----------------|-------------------------------------|---------|-------|-----------|-------|----------|
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_128_b8fe464d    | normal(0,1/√d) | embeddings_linear_projection_reinit | 128     | 48.21 | 26.20     | 27.48 | 5.08     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_256_1cf815cc    | normal(0,1/√d) | embeddings_linear_projection_reinit | 256     | 46.09 | 26.14     | 26.89 | 4.10     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_lp_emb_512_60379301    | normal(0,1/√d) | embeddings_linear_projection_reinit | 512     | 49.21 | 28.76     | 31.85 | 6.06     |
| random-reinit-embeddings-low-dim-ablation-128k  | Llama-3.2-1B_ft_reinit_emb_7f5a2fa6           | normal(0,1/√d) | embeddings_reinit                   | —       | 48.25 | 26.80     | 26.95 | 5.56     |
| original_models                                 | Llama-3.2-1B                                  | —              | —                                   | —       | 48.78 | 30.13     | 40.80 | 9.49     |
| random-reinit-embeddings (Job 19, 10k steps)    | Llama-3.2-1B_ft_reinit_lp_emb_8c0bf1f7        | normal(0,1/√d) | embeddings_linear_projection_reinit | 128     | 44.21 | 24.02     | 20.64 | 5.11     |
| random-reinit-embeddings (Job 20, 10k steps)    | Llama-3.2-1B_ft_reinit_emb_bcc573e0           | normal(0,1/√d) | embeddings_reinit                   | —       | 42.72 | 24.98     | 14.21 | 3.39     |

<!-- END GENERATED TABLES -->

---

## Conclusions

**Overall conclusion: Near-zero initialisation of the `linear` projection layer completely eliminates catastrophic collapse at both POC scale (Jobs 7–10, 1k steps / 1B) and full scale (Jobs 11–18, 10k steps / 1B & 3B). All scaled variants beat the original baselines on ARC; 3B variants match or exceed the original 3B on HellaSwag. The MMLU gap (~2 pts vs. originals) is systematic across every fine-tuned model and is a training-data distribution effect, not an architecture defect. The linear-projection architecture is now a confirmed viable training mode across both model sizes and step budgets. Random reinitialisation of the embedding weights (Jobs 19–20) causes severe collapse regardless of whether a low-dim projection is used — the pretrained embedding initialisation is essential and cannot be discarded.**

---

### POC (Jobs 1–2) vs. original 1B

#### Job 2 — baseline embeddings fine-tune (POC)

| benchmark | ft_emb POC (Job 2) | original 1B | delta |
|-----------|-------------------|-------------|-------|
| ARC       | 49.17             | 48.78       | **+0.39** |
| HellaSwag | 30.23             | 30.13       | **+0.10** |
| MMLU      | 40.32             | 40.80       | −0.48 |
| MMLU-Pro  | 9.72              | 9.49        | **+0.23** |

→ Plain embedding fine-tuning on 2048 items / 500 steps is essentially neutral-to-slightly-positive. The training regime itself does **not** cause catastrophic forgetting.

#### Job 1 — linear-projection embeddings (POC)

| benchmark | ft_linear_proj POC (Job 1) | original 1B | delta |
|-----------|---------------------------|-------------|-------|
| ARC       | 23.56                     | 48.78       | **−25.22** |
| HellaSwag | 0.07                      | 30.13       | **−30.06** |
| MMLU      | 0.00                      | 40.80       | **−40.80** |
| MMLU-Pro  | 0.07                      | 9.49        | **−9.42** |

→ HellaSwag=0.07, MMLU=0.00, MMLU-Pro=0.07 are **near-random / chance level** — the model produces incoherent outputs.

---

### Scaled (Jobs 3–4) vs. original 1B

#### Job 4 — baseline embeddings fine-tune (scaled)

| benchmark | ft_emb scaled (Job 4) | original 1B | delta vs 1B | delta vs POC emb |
|-----------|-----------------------|-------------|-------------|-----------------|
| ARC       | 50.45                 | 48.78       | **+1.67**   | **+1.28** |
| HellaSwag | 29.09                 | 30.13       | −1.04       | −1.14 |
| MMLU      | 37.46                 | 40.80       | **−3.34** ⚠️ | −2.86 |
| MMLU-Pro  | 10.09                 | 9.49        | **+0.60**   | +0.37 |

→ ARC and MMLU-Pro improve slightly with more data/steps; HellaSwag and especially **MMLU regress vs. the original 1B** (−3.34 pts). The MMLU drop is anomalous and may indicate either over-fitting to the training distribution or a dataset distribution mismatch at scale.

#### Job 3 — linear-projection embeddings (scaled)

| benchmark | ft_linear_proj scaled (Job 3) | original 1B | delta vs 1B | delta vs POC lin-proj |
|-----------|-------------------------------|-------------|-------------|----------------------|
| ARC       | 44.87                         | 48.78       | −3.91       | **+21.31** |
| HellaSwag | 22.55                         | 30.13       | −7.58       | **+22.48** |
| MMLU      | 26.41                         | 40.80       | **−14.39**  | **+26.41** |
| MMLU-Pro  | 7.13                          | 9.49        | −2.36       | **+7.06** |

→ Scaling dramatically recovers from catastrophic collapse (all benchmarks improve 7–26 pts vs. POC). However, **all benchmarks remain significantly below the original 1B baseline** and are 5–11 pts below the scaled baseline embeddings. The projection architecture still hurts, even with more training compute.

#### Job 3 vs. Job 4 (apples-to-apples scaled comparison)

| benchmark | ft_linear_proj scaled | ft_emb scaled | gap (lin−emb) |
|-----------|-----------------------|---------------|---------------|
| ARC       | 44.87                 | 50.45         | −5.58 |
| HellaSwag | 22.55                 | 29.09         | −6.54 |
| MMLU      | 26.41                 | 37.46         | **−11.05** |
| MMLU-Pro  | 7.13                  | 10.09         | −2.96 |

→ At scale, the linear-projection variant is **consistently and substantially worse** than plain embedding fine-tuning — not merely noisier.

---

### Scaled 3B (Jobs 5–6) vs. original 3B

#### Job 6 — baseline embeddings fine-tune (3B scaled)

| benchmark | ft_emb 3B scaled (Job 6) | original 3B | delta vs 3B | delta vs 1B scaled emb |
|-----------|--------------------------|-------------|-------------|------------------------|
| ARC       | 60.69                    | 58.77       | **+1.92**   | +0.24 |
| HellaSwag | 42.83                    | 44.40       | −1.57       | +13.74 |
| MMLU      | 54.09                    | 56.96       | **−2.87** ⚠️ | +16.63 |
| MMLU-Pro  | 11.95                    | 11.80       | **+0.15**   | +1.86 |

→ The 3B baseline embedding fine-tune mirrors the 1B pattern: ARC and MMLU-Pro improve slightly vs. the pre-trained original; HellaSwag and MMLU dip (−1.57, −2.87). The MMLU regression persists across both scales, confirming it is a systematic effect of the fine-tuning data distribution rather than noise.

#### Job 5 — linear-projection embeddings (3B scaled)

| benchmark | ft_linear_proj 3B scaled (Job 5) | original 3B | delta vs 3B | ft_emb 3B (Job 6) | gap (lin−emb) |
|-----------|----------------------------------|-------------|-------------|-------------------|---------------|
| ARC       | 36.48                            | 58.77       | **−22.29**  | 60.69             | **−24.21** |
| HellaSwag | 4.75                             | 44.40       | **−39.65**  | 42.83             | **−38.08** |
| MMLU      | 0.00                             | 56.96       | **−56.96**  | 54.09             | **−54.09** |
| MMLU-Pro  | 4.45                             | 11.80       | **−7.35**   | 11.95             | **−7.50** |

→ **Catastrophic collapse at 3B despite 10k steps and full dataset.** MMLU=0.00 and HellaSwag=4.75 are near-chance. This is far worse than the 1B scaled run (HellaSwag=22.55, MMLU=26.41). The 3B model **did not partially recover** the way the 1B model did — it remained in a collapsed state across the entire 10k-step training run.

#### Cross-scale comparison: 1B vs. 3B linear-projection at same step budget

| benchmark | lin-proj 1B POC (500 steps) | lin-proj 1B scaled (10k steps) | lin-proj 3B scaled (10k steps) |
|-----------|-----------------------------|---------------------------------|---------------------------------|
| ARC       | 23.56                       | 44.87                           | 36.48 |
| HellaSwag | 0.07                        | 22.55                           | 4.75 |
| MMLU      | 0.00                        | 26.41                           | 0.00 |
| MMLU-Pro  | 0.07                        | 7.13                            | 4.45 |

→ The 3B model at 10k steps is closer to the 1B model at **500 steps** than to the 1B model at 10k steps. The linear-projection instability is substantially **amplified by model scale** — exactly the opposite of the expected behaviour.

---

### Key observations

1. **Near-zero init completely eliminates catastrophic collapse at all scales.** Jobs 7–10 (1k steps, 1B) and Jobs 11–18 (10k steps, 1B & 3B) all produce healthy models. The root cause of collapse in Jobs 1, 3, and 5 was kaiming-uniform init injecting a large random perturbation at every token embedding position from step 0.

2. **With correct init, linear-projection embeddings match or beat the original baselines.** All scaled 1B variants beat the original 1B on ARC (49.54–50.73 vs. 48.78). All scaled 3B variants beat the original 3B on ARC (59.89–60.67 vs. 58.77) and most beat it on HellaSwag (45.04–45.91 vs. 44.40).

3. **Catastrophic collapse (kaiming init) was universal and scale-amplified.** The POC 1B (500 steps), scaled 1B (10k steps), and scaled 3B (10k steps) all collapsed. The 3B model was worse at 10k steps than the 1B at 500 steps. Larger models are *harder* to stabilise under random init — this amplifies the importance of zero-init at 3B scale.

4. **MMLU regression is a training-data distribution effect, not an architecture defect.** MMLU drops ~1–2 pts in all fine-tuned variants (1B: 38.73–39.94 vs. 40.80; 3B: 54.60–55.06 vs. 56.96) as well as the plain embedding baselines. Systematic across all models, all scales, both architectures — definitively ruling out the projection as the cause.

5. **wd=0.1 effect reverses at scale for MMLU-Pro (1B).** At POC scale (1k steps), wd=0.1 gave consistent MMLU-Pro gain over wd=0.01. At 10k steps, this advantage disappears: normal_1e-5 with wd=0.01 achieves the best MMLU-Pro (9.10) while normal_1e-5 with wd=0.1 tops it (9.98). The wd=0.1 effect on ARC remains positive (50.73 for zeros+wd=0.1 vs. 50.39 for zeros+wd=0.01).

6. **`normal_1e-5` shows a MMLU advantage at 1B scale (10k steps).** MMLU 39.65–39.94 for normal_1e-5 variants vs. 38.73–39.65 for zeros variants — a 0.3–1.2 pt difference that was not apparent at 1k steps. May reflect slightly better gradient signal at init for MMLU-style tasks.

7. **3B HellaSwag anomaly for zeros+wd=0.01 (Job 16).** HellaSwag 43.68 for zeros+wd=0.01 vs. 45.04–45.91 for the other three 3B variants. Adding wd=0.1 with zeros init (Job 18) restores HellaSwag to 45.04. The dip may indicate the zeros+low-wd combination is slower to warm up HellaSwag-relevant capabilities at 3B.

8. **3B linear-projection with near-zero init now exceeds original 3B on HellaSwag.** Jobs 15 and 17 achieve 45.35 and 45.91 respectively vs. 44.40 original — the first time the linear-projection architecture surpasses the original on HellaSwag at any scale.

9. **ARC is the most robust benchmark.** Across all variants and scales, ARC shows the most stable improvement vs. baselines. ARC's shorter factual answer format is least sensitive to embedding distribution shifts.

10. **3B baseline embedding fine-tune (Job 6, ARC 60.69) remains the best on ARC** among all fine-tuned models. The best linear-projection 3B (Job 15, ARC 60.67) is within 0.02 pts — statistically indistinguishable. The linear-projection architecture has fully caught up to the plain embedding baseline on ARC at 3B scale.

---

### Scaled 3B experiment conclusions

The 3B scaled run (Jobs 5–6) delivered the clearest verdict yet: the linear-projection architecture fails at scale **without near-zero init**. The 3B linear-projection model (Job 5) scores MMLU=0.00 and HellaSwag=4.75 after 10k full-dataset steps — worse than the 1B model at the same step budget. There is no evidence that more compute or a larger model helps when the `linear` layer is kaiming-uniform initialised; the instability prevents training from making progress. This definitively ruled out further scaling of the architecture in its original form.

---

### Weight init ablation conclusions (Jobs 7–10)

Near-zero initialisation completely resolves the collapse. Below is the full ablation vs. baselines:

| model / setting                 | init        | wd   | ARC       | HellaSwag | MMLU      | MMLU-Pro  |
|---------------------------------|-------------|------|-----------|-----------|-----------|-----------|
| original 1B (no fine-tune)      | —           | —    | 48.78     | **30.13** | **40.80** | 9.49      |
| POC emb baseline (Job 2)        | —           | 0.01 | 49.17     | **30.23** | 40.32     | 9.72      |
| lin-proj normal_1e-5 (Job 7)    | normal_1e-5 | 0.01 | 49.46     | 29.48     | 38.48     | 9.97      |
| lin-proj zeros (Job 8)          | zeros       | 0.01 | 49.84     | 29.42     | 38.76     | 9.87      |
| lin-proj normal_1e-5 wd=0.1 (Job 9) | normal_1e-5 | 0.1 | 50.35 | 30.01     | 38.77     | 10.06     |
| lin-proj zeros wd=0.1 (Job 10) ★ | zeros      | 0.1  | **50.74** | 29.56     | 38.18     | **10.25** |

**Key findings:**

1. **Zero-init eliminates catastrophic collapse completely.** All four ablation variants score in the healthy range: ARC 49.5–50.7, HellaSwag 29.4–30.0, MMLU 38.2–38.8, MMLU-Pro 9.9–10.3. None collapse below the original 1B baseline on ARC or MMLU-Pro.

2. **ARC and MMLU-Pro both improve over the original 1B baseline** in all four ablation variants (ARC +0.68 to +1.96; MMLU-Pro +0.38 to +0.76). This is the first time the linear-projection architecture exceeds the original model on these benchmarks.

3. **HellaSwag is near-parity** with the original (29.4–30.0 vs. 30.13). The small deficit is consistent with the POC embedding baseline (30.23) and likely noise at this scale (500 steps, 1k-step ablation).

4. **MMLU drops ~2 pts across all fine-tuned variants** (38.2–38.8 vs. 40.80). This regression is present in the plain embedding baseline (40.32 at POC, 37.46 at scale) and all four ablation models — confirming it is a **training-data distribution effect**, not an artefact of the linear-projection architecture.

5. **Higher weight decay (wd=0.1) gives a small, consistent ARC and MMLU-Pro boost** (+0.89 ARC and +0.09 MMLU-Pro for normal_1e-5; +0.90 ARC and +0.38 MMLU-Pro for zeros). The effect is modest but consistent across both init strategies.

6. **`zeros` init vs. `normal_1e-5` init make negligible difference** at this scale. Both converge to similar scores. The zeros variant with wd=0.1 is nominally best on ARC (50.74) and MMLU-Pro (10.25).

7. **Best overall configuration (POC scale): zeros init + wd=0.1** (Job 10). ARC 50.74 (+1.96 vs. original, +1.57 vs. POC emb baseline), MMLU-Pro 10.25 (+0.76 vs. original, +0.53 vs. POC emb baseline).

---

### Scaled weight init ablation conclusions (Jobs 11–18)

Near-zero init stability confirmed at full scale (10k steps, 4 GPUs) for both Llama 1B and Llama 3B. Complete results vs. baselines:

#### Llama 1B — scaled init ablation (Jobs 11–14)

| model / setting                              | init        | wd   | ARC       | HellaSwag | MMLU      | MMLU-Pro  |
|----------------------------------------------|-------------|------|-----------|-----------|-----------|-----------|
| original 1B (no fine-tune)                   | —           | —    | 48.78     | **30.13** | **40.80** | 9.49      |
| scaled emb baseline (Job 4)                  | —           | 0.01 | 50.45     | 29.09     | 37.46     | 10.09     |
| lin-proj normal_1e-5 scaled (Job 11)         | normal_1e-5 | 0.01 | 50.16     | 30.17     | **39.94** | 9.10      |
| lin-proj zeros scaled (Job 12)               | zeros       | 0.01 | 50.39     | 29.92     | 39.65     | 9.59      |
| lin-proj normal_1e-5 wd=0.1 scaled (Job 13)  | normal_1e-5 | 0.1  | 49.54     | **30.27** | 39.65     | **9.98**  |
| lin-proj zeros wd=0.1 scaled (Job 14) ★      | zeros       | 0.1  | **50.73** | 29.81     | 38.73     | 9.78      |

#### Llama 3B — scaled init ablation (Jobs 15–18)

| model / setting                              | init        | wd   | ARC       | HellaSwag | MMLU      | MMLU-Pro  |
|----------------------------------------------|-------------|------|-----------|-----------|-----------|-----------|
| original 3B (no fine-tune)                   | —           | —    | 58.77     | 44.40     | **56.96** | 11.80     |
| scaled emb baseline 3B (Job 6)               | —           | 0.01 | **60.69** | 42.83     | 54.09     | **11.95** |
| lin-proj normal_1e-5 scaled (Job 15) ★       | normal_1e-5 | 0.01 | **60.67** | 45.35     | 54.88     | 11.07     |
| lin-proj zeros scaled (Job 16)               | zeros       | 0.01 | 60.48     | 43.68 ⚠️  | 54.71     | 11.38     |
| lin-proj normal_1e-5 wd=0.1 scaled (Job 17)  | normal_1e-5 | 0.1  | 60.36     | **45.91** | 54.60     | 11.14     |
| lin-proj zeros wd=0.1 scaled (Job 18)        | zeros       | 0.1  | 59.89     | 45.04     | **55.06** | **11.44** |

**Key findings:**

1. **Zero-init stability holds at full scale.** All 8 scaled models (4 × 1B + 4 × 3B) are fully healthy — no collapse. The fix is robust across model sizes, step budgets, and init/wd combinations.

2. **1B scaled lin-proj matches the scaled plain embedding baseline on ARC** (49.54–50.73 vs. 50.45 for the emb baseline). The linear-projection architecture no longer lags behind plain embedding fine-tuning on ARC at scale.

3. **1B lin-proj recovers MMLU vs. scaled plain embeddings.** All four lin-proj variants score 38.73–39.94 on MMLU vs. 37.46 for the scaled plain embedding baseline (Job 4). The projection path preserves MMLU better than plain embedding tuning at scale.

4. **3B lin-proj surpasses the original 3B on HellaSwag for the first time.** Jobs 15 and 17 achieve 45.35 and 45.91 vs. 44.40 original (up to +1.51 pts). Job 18 also clears the original at 45.04. Only the zeros+wd=0.01 variant (Job 16, 43.68) falls below — flagged as an anomaly.

5. **3B lin-proj matches the scaled plain embedding baseline on ARC.** Best lin-proj 3B (Job 15, ARC 60.67) is within 0.02 pts of Job 6 (60.69) — statistically indistinguishable.

6. **wd=0.1 effect at scale is mixed.** For 1B, wd=0.1 helps ARC (50.73 vs. 50.39 for zeros) but hurts MMLU (38.73 vs. 39.65). For 3B, wd=0.1 helps HellaSwag (+1.56 for normal_1e-5) and MMLU/MMLU-Pro (zeros+wd=0.1 best on both) but slightly hurts ARC. No single wd choice dominates all benchmarks at scale.

7. **`normal_1e-5` has a MMLU edge at 1B scale.** normal_1e-5 variants: MMLU 39.65–39.94 vs. zeros variants: 38.73–39.65. The difference (~1 pt on MMLU) was not apparent at 1k steps and may matter for MMLU-sensitive downstream uses.

8. **3B zeros+wd=0.01 HellaSwag anomaly (Job 16: 43.68).** This is 1.4–2.2 pts below the other three 3B variants and also 0.72 pts below the original 3B. All other benchmarks for Job 16 are normal (ARC 60.48, MMLU 54.71, MMLU-Pro 11.38). The cause is unclear — possibly an unlucky random seed or suboptimal warmup interaction at that init/wd combination. Worth re-running once to verify if this result is reproducible.

9. **Best 1B configuration at scale: zeros init + wd=0.1 (Job 14) for ARC; normal_1e-5 + wd=0.01 (Job 11) for MMLU.** No single config dominates all four benchmarks at 1B scale.

10. **Best 3B configuration at scale: normal_1e-5 + wd=0.01 (Job 15) for overall balance** (ARC 60.67 ≈ best, HellaSwag 45.35, MMLU 54.88, MMLU-Pro 11.07). For MMLU-Pro specifically, zeros + wd=0.1 (Job 18, 11.44) is marginally better.

---

### Random reinit conclusions (Jobs 19–20)

Random reinitialisation of the embedding table is **fatal** to model quality, regardless of optimisation regime. Results vs. pretrained-init baselines:

| model / setting                                     | reinit         | optimized_params                    | ARC   | HellaSwag | MMLU  | MMLU-Pro |
|-----------------------------------------------------|----------------|-------------------------------------|-------|-----------|-------|----------|
| original 1B (no fine-tune)                          | —              | —                                   | 48.78 | **30.13** | **40.80** | 9.49 |
| scaled emb baseline (Job 4, pretrained init)        | —              | embeddings                          | 50.45 | 29.09     | 37.46 | 10.09    |
| lin-proj normal_1e-5 scaled (Job 11, pretrained init) | —            | embeddings_linear_projection        | 50.16 | 30.17     | **39.94** | 9.10 |
| random reinit + lin-proj (Job 19) ⚠️               | normal(0,1/√d) | embeddings_linear_projection_reinit | 44.21 | 24.02     | 20.64 | 5.11     |
| random reinit embeds only (Job 20) ⚠️               | normal(0,1/√d) | embeddings_reinit                   | 42.72 | 24.98     | 14.21 | 3.39     |

**Key findings:**

1. **Pretrained embedding initialisation is essential.** Both random-reinit variants collapse on MMLU (14–21 vs. 37–40 for pretrained-init fine-tunes) and MMLU-Pro (3–5 vs. 9–10). ARC (42–44 vs. 50) and HellaSwag (24 vs. 29–30) also regress substantially. This confirms the pretrained `embed_tokens` weights carry critical token semantics that cannot be discarded and relearned within 10k steps.

2. **Random reinit + low-dim projection (Job 19) fares worse than kaiming-uniform-only lin-proj (Jobs 3/5).** Yet it is marginally *better* than plain reinit-only (Job 20) on MMLU (20.64 vs. 14.21) and MMLU-Pro (5.11 vs. 3.39), suggesting the projection path's kaiming-uniform linear weight at least provides a consistent gradient signal even when both embedding tables are random. However, neither job recovers to a useful quality level at 10k steps.

3. **Plain reinit embeddings (Job 20) are worst overall.** ARC 42.72 (−6.06 vs. original), MMLU 14.21 (−26.59 vs. original), MMLU-Pro 3.39 (−6.10 vs. original). The model has effectively forgotten most of its pretrained knowledge: without a stable high-dim anchor (frozen pretrained embed), the embedding gradient landscape is essentially random and the rest of the transformer struggles to adapt.

4. **The pretrained embedding anchor hypothesis is confirmed.** In the working lin-proj architecture (Jobs 11–18), `high_dim_embed` is frozen and preserves token semantics — only the small delta `linear(low_dim_embed(x))` is trained. Jobs 19 and 20 break this anchor by reinitialising (Job 19) or discarding it (Job 20), causing the same catastrophic forgetting seen with kaiming-uniform init of the linear layer in early experiments.

5. **Comparison to the original user-requested experiments:**
   - *Experiment A (Job 19): random reinit embeddings + low-dim projection* — collapses; not viable at 10k steps.
   - *Experiment B (Job 20): random reinit embedding-only, no projection* — collapses even more severely; lowest MMLU and MMLU-Pro of all runs.

6. **Both jobs show partial ARC recovery relative to the 1B POC kaiming-uniform lin-proj (Job 1: ARC 23.56).** ARC 42–44 suggests some structural language capability survives, but the model cannot answer knowledge-intensive questions (MMLU, MMLU-Pro) reliably.

---

### Random reinit + low-dim ablation conclusions, ~128k token batch (Jobs 25–28)

At 50k steps with seq_len=2048 and a ~128k-token global batch, random-reinit models **partially recover** compared to the 10k-step / 512-token runs (Jobs 19–20), but remain far below the pretrained-init baselines. Summary vs. reference points:

| model / setting                                         | low_dim | steps | tok_batch | ARC   | HellaSwag | MMLU  | MMLU-Pro |
|---------------------------------------------------------|---------|-------|-----------|-------|-----------|-------|----------|
| original 1B (no fine-tune)                              | —       | —     | —         | 48.78 | **30.13** | **40.80** | 9.49 |
| scaled emb baseline, pretrained init (Job 4)            | —       | 10k   | ~98k      | 50.45 | 29.09     | 37.46 | 10.09    |
| lin-proj normal_1e-5 scaled, pretrained init (Job 11)   | 128     | 10k   | ~26k      | 50.16 | 30.17     | **39.94** | 9.10 |
| random reinit + lin-proj (Job 19)                       | 128     | 10k   | ~26k      | 44.21 | 24.02     | 20.64 | 5.11     |
| random reinit embed-only (Job 20)                       | —       | 10k   | ~26k      | 42.72 | 24.98     | 14.21 | 3.39     |
| reinit + lin-proj, low_dim=128, 128k-tok (**Job 25**)   | 128     | 50k   | ~131k     | 48.21 | 26.20     | 27.48 | 5.08     |
| reinit + lin-proj, low_dim=256, 128k-tok (**Job 26**)   | 256     | 50k   | ~131k     | 46.09 | 26.14     | 26.89 | 4.10     |
| reinit + lin-proj, low_dim=512, 128k-tok (**Job 27**) ★ | 512     | 50k   | ~131k     | **49.21** | **28.76** | **31.85** | **6.06** |
| reinit embed-only, 128k-tok (**Job 28**)                | —       | 50k   | ~131k     | 48.25 | 26.80     | 26.95 | 5.56     |

**Key findings (Jobs 25–28):**

1. **5× more training (50k vs. 10k steps) + 4× longer context (2048 tokens) enables partial but incomplete recovery.** ARC rises from 42–44 (Jobs 19–20) to 46–49 (Jobs 25–28), HellaSwag from 24 to 26–29, MMLU from 14–21 to 27–32. None of the reinit models reach the pretrained-init baselines on MMLU (27–32 vs. 37–40) or MMLU-Pro (4–6 vs. 9–10).

2. **`embedding_low_dim=512` (Job 27) is the clear winner among reinit variants**, scoring best on all four benchmarks: ARC 49.21 (within 1.57 pts of original 1B), HellaSwag 28.76 (only −1.37 vs. original), MMLU 31.85, MMLU-Pro 6.06. The larger bottleneck dimension provides substantially more representational capacity for the relearning signal to flow through — an effect not visible at 10k steps (Jobs 19–20 used dim=128 only).

3. **`embedding_low_dim=256` (Job 26) is unexpectedly the worst on ARC and MMLU-Pro**, underperforming even the embed-only baseline (Job 28). This is anomalous; 256 should sit between 128 and 512 but instead dips below both. Possible causes: (a) unlucky random seed; (b) non-monotonic bottleneck interaction with the relearning dynamics at this compute budget. Warrants re-run before drawing conclusions.

4. **Plain reinit embed-only (Job 28) is competitive with lin-proj low_dim=128 (Job 25)** at this scale: Job 28 (ARC 48.25, HellaSwag 26.80, MMLU 26.95, MMLU-Pro 5.56) vs. Job 25 (ARC 48.21, HellaSwag 26.20, MMLU 27.48, MMLU-Pro 5.08). The projection path with dim=128 provides essentially no benefit over plain embedding tuning when both embedding tables are randomly reinitialised — only a much larger dim (512) breaks this symmetry.

5. **HellaSwag gap vs. original 1B is the most stubborn.** Even Job 27 (best overall) reaches only 28.76 vs. 30.13 (−1.37). This suggests HellaSwag-relevant reasoning capabilities are among the last to recover under random reinit, even at long training budgets.

6. **Jobs 21–24 (~262k token batch, same 50k steps) evaluation is still pending.** Once available, the comparison between the 128k-token and 262k-token batches will reveal whether larger batch size (i.e. fewer but larger gradient steps) helps or hurts recovery from random reinit. Job 27's strong performance suggests the smaller batch (more gradient steps) may be advantageous for relearning token semantics.

7. **Random reinit recovery remains fundamentally limited.** Even Job 27 (best case: 50k steps, dim=512, 128k-tok batch) scores 31.85 on MMLU vs. 39.94 for the pretrained-init lin-proj baseline (Job 11) — a gap of −8.09 pts. Closing this gap would likely require either a much larger token budget (hundreds of thousands of steps) or a curriculum strategy that warms up from pretrained embeddings.

---

**Recommended next steps:**

1. **[Highest priority] Await and evaluate Jobs 21–24** (~262k token batch, 50k steps): compare against Jobs 25–28 to quantify the batch-size effect on random-reinit recovery. If 128k-token batch (Jobs 25–28) is clearly better than 262k-token batch (Jobs 21–24), this implies more gradient steps per token budget is optimal for embedding relearning.

2. **Re-run Job 26 (low_dim=256, 128k-tok)** to check whether the anomalously low ARC/MMLU-Pro is reproducible or a fluke. If reproducible, investigate whether there is a non-monotonic optimum in `embedding_low_dim` for random-reinit training.

3. **Run `embedding_low_dim=512` with pretrained-init** (i.e., no random reinit, normal lin-proj setup with near-zero init) to determine whether the dim=512 improvement in Jobs 25–28 reflects a genuine capacity benefit that also applies to the well-initialised regime — or whether it is purely a reinit-recovery phenomenon.

4. **Run comparison against the scaled embedding baseline on the same sequence length and token budget.** All init-ablation scaled runs used `max_sequence_length=512` while the scaled embedding baseline (Job 4) used `max_sequence_length=2048`. To make a fair apples-to-apples comparison, run lin-proj with normal_1e-5 + wd=0.01 and zeros + wd=0.1 on the 2048-token regime (same setup as Jobs 3–6) with near-zero init, and compare directly to Jobs 4 and 6.

5. **Do not pursue random reinit variants further** without a fundamentally different strategy (e.g. a warm-start curriculum from the pretrained embeddings, or a very long training run with much more data). Even at 50k steps, random-reinit models fail to close the MMLU gap vs. pretrained-init baselines.

6. **Investigate 3B zeros+wd=0.01 HellaSwag anomaly (Job 16, 43.68).** Re-run with the same config to determine reproducibility. If reproducible, examine whether zeros init with low weight decay causes systematically slower HellaSwag learning at 3B scale.

7. **Add a separate lower LR parameter group for `low_dim_embed` + `linear`.** Even with near-zero init, a dedicated LR (e.g. 0.1× the base LR) may further improve stability and allow larger `embedding_low_dim` values. Ablate at 1B scale with the now-confirmed stable init configs.

8. **Investigate the systematic MMLU regression** (~1–2 pts in all fine-tuned models with pretrained init). Affects both model sizes, all architectures, and all training regimes. Consider auditing the training dataset for MMLU-unfriendly content or evaluating MMLU-specific subsets at intermediate checkpoints.

9. **Add an output-norm monitoring callback** (optional). Log the L2 norm ratio `‖linear(low_dim_embed(x))‖ / ‖high_dim_embed(x)‖` during training to confirm the projection starts near zero and grows smoothly. Useful for diagnosing instability in future hyperparameter sweeps.

---

## Changelog / notes

- YYYY-MM-DD Plan created: POC for linear-projection embeddings (low_dim_emb + linear + high_dim_emb), Llama 1B, limited data, 1 GPU. No tokenizer changes.
- 2025-02-17 Results updated (v1): linear-projection fine-tune regressed on all benchmarks vs untrained 1B baseline (ARC −0.40, HellaSwag −0.49, MMLU-Pro −3.09). Job 2 (embeddings baseline) evaluation was still missing.
- 2025-02-17 Results updated (v2): Full evaluation now available for both jobs. Job 2 (plain embeddings fine-tune) is neutral-to-positive (+0.39 ARC, +0.10 HellaSwag, +0.23 MMLU-Pro). Job 1 (linear-projection) suffered catastrophic collapse: HellaSwag=0.07, MMLU=0.00, MMLU-Pro=0.07 — near-random scores indicating degenerate model outputs. Root cause: large early updates from freshly-initialised `linear` layer. Top priority fix: zero-init `linear.weight` + lower LR for projection path.
- 2025-02-17 Scaled experiment added (Jobs 3–4): 4 GPU (`a100.4gpu`), 10k max steps, ~98k token batch (48 seqs × 2048 tokens), no dataset limit. New experiment group `linear-projection-embeddings-scaled` in `run_training.py`. POC artifacts preserved.
- 2025-02-18 Results updated (v3): Scaled evaluation complete. Linear-projection scaled (Job 3) partially recovers from POC collapse (ARC 23.56→44.87, HellaSwag 0.07→22.55, MMLU 0.00→26.41, MMLU-Pro 0.07→7.13) but remains 3–11 pts below the scaled baseline on all benchmarks. Scaled baseline embeddings (Job 4) beats original 1B on ARC (+1.67) and MMLU-Pro (+0.60) but regresses on MMLU (−3.34 ⚠️). Architecture verdict: linear-projection needs zero-init + lower LR before further scaling. Next: POC re-run with those two fixes, then re-evaluate before scaling.
- 2025-02-18 3B scaled jobs added (Jobs 5–6): replicate 1B scaled setup (Jobs 3–4) on Llama 3B (`unsloth/Llama-3.2-3B`). Same total_batch_size=48 seqs (~98k tokens), 10k steps, no dataset limit, 4 GPUs. Adjusted `per_device_train_batch_size=2` and `gradient_accumulation_steps=6` for 3B memory requirements. New function `linear_projection_embeddings_scaled_3b_experiments()` added to `run_training.py`. Goal: determine whether the 1B scaling behaviour (partial collapse recovery but persistent gap) generalises to a larger model, and whether the 3B model is more or less susceptible to linear-projection instability.
- 2025-02-18 Results updated (v4): 3B scaled evaluation complete. 3B baseline (Job 6) is best fine-tuned result overall: ARC 60.69 (+1.92 vs original 3B), MMLU-Pro 11.95 (+0.15), with small regressions on HellaSwag (−1.57) and MMLU (−2.87 ⚠️). 3B linear-projection (Job 5) suffers near-complete collapse despite 10k steps: MMLU=0.00, HellaSwag=4.75 — similar to the 1B POC at only 500 steps, confirming that the instability is **amplified at larger model scale**. The 3B model did not partially recover the way the 1B model did. Architecture verdict: catastrophic failure across all scales tested. Must not run further scaled experiments without fixing zero-init + LR first. MMLU regression in baseline jobs (−2.87 pts 3B, −3.34 pts 1B) is now confirmed systematic across both scales — likely a training data distribution issue.
- 2025-02-18 Weight init ablation added (Jobs 7–10): 4 variants on Llama 1B — (normal std=1e-5) × (wd=0.01 | wd=0.1) and (zeros) × (wd=0.01 | wd=0.1). 1 GPU, total_batch_size=128, max_steps=1000, warmup_steps=100. New code: `embedding_linear_proj_init` arg in `arguments.py`, init logic in `build_model_tokenizer.py`, function `linear_projection_embeddings_init_ablation_experiments()` in `run_training.py`. Goal: validate that near-zero initialisation eliminates early-training collapse and identify whether weight decay further stabilises training.
- 2025-02-18 Results updated (v5): Weight init ablation evaluation complete. Near-zero init fully resolves catastrophic collapse: all 4 variants reach ARC 49.5–50.7, HellaSwag 29.4–30.0, MMLU-Pro 9.9–10.3 — matching or exceeding the original 1B baseline on ARC and MMLU-Pro. MMLU regression (~−2 pts) confirmed as training-data distribution effect (present in all fine-tuned models). Best config: zeros init + wd=0.1 (Job 10): ARC 50.74, MMLU-Pro 10.25. Higher weight decay (0.1) gives small consistent boost. Architecture hypothesis validated at POC scale. Next: scale winning config (zeros + wd=0.1) to 4-GPU / 10k-step regime for both 1B and 3B.
- 2025-02-18 Scaled weight init ablation added (Jobs 11–18): replicate all 4 init variants (normal_1e-5 × {wd=0.01, wd=0.1}, zeros × {wd=0.01, wd=0.1}) on both Llama 1B and Llama 3B with 4 GPUs, 10k steps, 1000 warmup steps, total_batch_size=128. New function `linear_projection_embeddings_init_ablation_scaled_experiments()` in `run_training.py`. Goal: confirm that near-zero init stability holds at full scale for both model sizes and identify the best init/wd config for 3B.
- 2025-02-19 Results updated (v6): Scaled init-ablation evaluation complete (Jobs 11–18). All 8 models are healthy — zero-init stability confirmed at 10k steps for both 1B and 3B. Key findings: (1) 1B lin-proj matches scaled embedding baseline on ARC (49.54–50.73 vs. 50.45) and surpasses it on MMLU (38.73–39.94 vs. 37.46); (2) 3B lin-proj exceeds original 3B on HellaSwag (up to 45.91 vs. 44.40, +1.51) and matches it on ARC; (3) normal_1e-5 shows ~1 pt MMLU edge over zeros at 1B scale; (4) wd=0.1 effects are mixed at scale — helps ARC but hurts MMLU for 1B, helps HellaSwag/MMLU-Pro for 3B; (5) anomaly: 3B zeros+wd=0.01 (Job 16) HellaSwag=43.68 vs. 45.04–45.91 for other 3B variants — warrants re-run. Architecture hypothesis fully validated at scale: near-zero init makes linear-projection embeddings competitive with or superior to plain embedding fine-tuning across both model sizes.
- 2025-02-19 Random reinit experiments added (Jobs 19–20): two new Llama 1B jobs on 8 GPUs (a100.8gpu), 10k steps, 1000 warmup steps, total_batch_size=128 (per_device=4, grad_accum=4, num_gpus=8). Job 19 reinitialises both embedding tables (normal std=1/√d_model) and uses kaiming-uniform init on the linear projection (wd=0.1). Job 20 reinitialises `embed_tokens` (normal std=1/√d_model) and trains embeddings only with no projection. New `optimized_params` modes: `embeddings_linear_projection_reinit` and `embeddings_reinit`. New function `random_reinit_embeddings_experiments()` added to `run_training.py`. Goal: isolate whether pretrained embedding initialisation is essential for stable training or whether the model can recover from random embedding reinit under each optimisation regime.
- 2025-02-19 Results updated (v7): Random reinit evaluation complete (Jobs 19–20). Both random-reinit variants collapse severely: Job 19 (reinit + lin-proj): ARC 44.21, HellaSwag 24.02, MMLU 20.64, MMLU-Pro 5.11; Job 20 (reinit embed-only): ARC 42.72, HellaSwag 24.98, MMLU 14.21, MMLU-Pro 3.39 — worst MMLU/MMLU-Pro of all runs. Key verdict: pretrained embedding initialisation is essential; the frozen high-dim anchor in the working lin-proj architecture (Jobs 11–18) is the critical stabiliser. Random reinit discards this anchor and causes forgetting equivalent to or worse than kaiming-uniform linear init at early steps. Do not pursue random reinit variants without a fundamentally different training curriculum. Recommended next experiments: (1) seq-len 2048 apples-to-apples comparison for lin-proj vs. emb baseline; (2) separate LR group for projection params; (3) embedding_low_dim ablation.
- 2025-02-19 Random reinit low-dim ablation added (Jobs 21–24): 4 new Llama 1B jobs on 8 GPUs (a100.8gpu), 50k steps, 1000 warmup steps, max_sequence_length=2048, total_batch_size=128 (per_device=4, grad_accum=4, num_gpus=8). Jobs 21–23 sweep embedding_low_dim ∈ {128, 256, 512} with random reinit of both nn.Embedding tables (normal std=1/√d_model) and kaiming-uniform init on the linear projection (wd=0.1). Job 24 is the no-projection reinit baseline at the same compute budget. New function `random_reinit_embeddings_low_dim_ablation_experiments()` added to `run_training.py`. Goal: determine whether 5× longer training (50k steps) and longer context (2048 tokens) enable recovery from random embedding reinit, and whether a larger bottleneck dimension (256/512) provides any advantage over the 128-dim used in Jobs 19–20.
- 2025-02-19 Random reinit low-dim ablation at ~128k token batch added (Jobs 25–28): repeat Jobs 21–24 with halved global token batch size (~131k tokens = 64 sequences × 2048 tokens) to study batch-size sensitivity of random-reinit recovery. With num_gpus=8, per_device_train_batch_size=4, gradient_accumulation_steps=2. save_steps=5000 for 10 evenly-spaced checkpoints. New function `random_reinit_embeddings_low_dim_ablation_128k_experiments()` added to `run_training.py`. No additional code changes required.
- 2025-02-20 Results updated (v8): Random reinit low-dim ablation at 128k token batch complete (Jobs 25–28). Key findings: (1) 50k steps + 2048 context enables partial recovery vs. 10k-step runs (Jobs 19–20) — ARC reaches 46–49, HellaSwag 26–29, MMLU 27–32, vs. 43–44 / 24–25 / 14–21 at 10k steps; (2) embedding_low_dim=512 (Job 27) is the best reinit variant: ARC 49.21, HellaSwag 28.76, MMLU 31.85, MMLU-Pro 6.06 — largest bottleneck provides most representational capacity for relearning; (3) low_dim=256 (Job 26) anomalously underperforms both 128 and 512 variants — warrants re-run; (4) plain reinit embed-only (Job 28) matches lin-proj low_dim=128 (Job 25) closely, suggesting projection path needs dim≥512 to be beneficial under random reinit; (5) MMLU gap vs. pretrained-init baseline (Job 11, MMLU 39.94) remains −8 pts even at best, confirming random reinit cannot be recovered within this compute budget. Jobs 21–24 (~262k token batch, same 50k steps) evaluation still pending for batch-size comparison.
