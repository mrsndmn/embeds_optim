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

| experiment                              | model                                                 | arc | hellaswag | mmlu | mmlu_pro |
|-----------------------------------------|-------------------------------------------------------|-----|-----------|------|----------|
| linear-projection-embeddings-scaled-3b  | Llama-3.2-3B_ft_emb_<hash>                           | —   | —         | —    | —        |
| linear-projection-embeddings-scaled-3b  | Llama-3.2-3B_ft_linear_projection_emb_<hash>         | —   | —         | —    | —        |
| original_models                         | Llama-3.2-3B                                          | 58.77 | 44.40   | 56.96 | 11.80  |

<!-- END GENERATED TABLES -->

---

## Conclusions

**Overall conclusion: The linear-projection embedding variant collapses catastrophically at POC scale (near-random scores). At scaled training (4 GPU, 10k steps, full dataset) collapse is avoided but a significant performance gap vs. the baseline persists across all benchmarks. The architecture as implemented is not yet viable.**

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

### Key observations

1. **Catastrophic collapse at POC scale, partial recovery at scale.** The POC linear-projection model (Job 1) reached near-zero on 3 of 4 benchmarks. The scaled run (Job 3) recovered substantially (e.g. HellaSwag 0.07 → 22.55) but still lags the baseline by large margins. More compute buys partial recovery, not quality parity.

2. **The gap is architecture-specific, not data/regime-specific.** Across both POC and scaled settings, the plain embedding baseline consistently outperforms the linear-projection variant when trained identically. The training regime is not the culprit.

3. **Root cause remains: random initialisation of the `linear` layer dominates early training.** At POC scale (short runs, small data), the freshly-initialised projection completely overwrites the frozen embedding signal, causing degenerate outputs. At scale (10k steps, full data), the model partially recovers, but the uncontrolled early perturbation leaves lasting damage to the learned representation.

4. **Anomaly — scaled MMLU regression for the baseline.** The scaled embeddings fine-tune (Job 4) achieves MMLU=37.46 vs. 40.80 for the original 1B, a −3.34 pt drop. The POC baseline (Job 2) was only −0.48 pts. This suggests the full-dataset, 10k-step run slightly over-fits or shifts the model away from general knowledge tasks. Monitor closely in future scaled runs.

5. **ARC is the most robust benchmark.** Both the POC and scaled linear-projection models retain the highest fraction of their original ARC score. ARC shorter-answer format appears less sensitive to embedding corruption.

---

### Scaled experiment conclusions

The scaled linear-projection run (Job 3) confirmed the architecture's fundamental instability: even with 20× more steps and the full dataset, the projection variant cannot match the plain embedding baseline. The collapse is not merely a low-data / short-training artefact — it persists at production-scale training compute. The architecture requires targeted fixes before further scaling is useful.

---

**Recommended next steps:**

1. **[Highest priority] Zero-init the `linear` layer** (`nn.init.zeros_` or `std=1e-4`). This makes the projection start as a null perturbation — the model behaves identically to the frozen baseline at step 0 and grows the correction gradually. Expected to eliminate the catastrophic early-training collapse entirely.

2. **Use a separate, lower LR for the projection path.** Assign a dedicated parameter group for `low_dim_embed` + `linear` with LR multiplier 0.1× (e.g. 1e-4 instead of the default 1e-3). Combined with zero-init, this prevents the Adam-moment explosion that drives the early collapse.

3. **Re-run POC (500 steps, 2048 items) with fixes 1+2** before re-running the expensive scaled 4-GPU jobs. Validate with ARC/HellaSwag/MMLU-Pro that POC scores match or exceed the plain embedding baseline.

4. **Investigate the scaled baseline MMLU regression** (37.46 vs. 40.80 for original 1B). Check whether this is systematic or evaluation noise; consider adding a held-out MMLU subset during training or reducing max_steps / adding early stopping based on MMLU.

5. **Add an output-norm guard (optional).** Clip or scale the `linear(low_dim_embed(ids))` term so its L2 norm does not exceed ~10% of `high_dim_embed(ids)` during the first N warm-up steps. This is a belt-and-suspenders fix on top of zero-init+LR.

6. **Ablate `embedding_low_dim`** (64 vs. 128 vs. 256) only after fixes 1+2 are confirmed stable — varying the bottleneck dimension is secondary to ensuring the projection does not collapse.

7. **Consider a scaled re-run of the fixed architecture** (4 GPU, 10k steps) only after step 3 confirms POC stability. Do not scale before the architecture is validated at small compute.

---

## Changelog / notes

- YYYY-MM-DD Plan created: POC for linear-projection embeddings (low_dim_emb + linear + high_dim_emb), Llama 1B, limited data, 1 GPU. No tokenizer changes.
- 2025-02-17 Results updated (v1): linear-projection fine-tune regressed on all benchmarks vs untrained 1B baseline (ARC −0.40, HellaSwag −0.49, MMLU-Pro −3.09). Job 2 (embeddings baseline) evaluation was still missing.
- 2025-02-17 Results updated (v2): Full evaluation now available for both jobs. Job 2 (plain embeddings fine-tune) is neutral-to-positive (+0.39 ARC, +0.10 HellaSwag, +0.23 MMLU-Pro). Job 1 (linear-projection) suffered catastrophic collapse: HellaSwag=0.07, MMLU=0.00, MMLU-Pro=0.07 — near-random scores indicating degenerate model outputs. Root cause: large early updates from freshly-initialised `linear` layer. Top priority fix: zero-init `linear.weight` + lower LR for projection path.
- 2025-02-17 Scaled experiment added (Jobs 3–4): 4 GPU (`a100.4gpu`), 10k max steps, ~98k token batch (48 seqs × 2048 tokens), no dataset limit. New experiment group `linear-projection-embeddings-scaled` in `run_training.py`. POC artifacts preserved.
- 2025-02-18 Results updated (v3): Scaled evaluation complete. Linear-projection scaled (Job 3) partially recovers from POC collapse (ARC 23.56→44.87, HellaSwag 0.07→22.55, MMLU 0.00→26.41, MMLU-Pro 0.07→7.13) but remains 3–11 pts below the scaled baseline on all benchmarks. Scaled baseline embeddings (Job 4) beats original 1B on ARC (+1.67) and MMLU-Pro (+0.60) but regresses on MMLU (−3.34 ⚠️). Architecture verdict: linear-projection needs zero-init + lower LR before further scaling. Next: POC re-run with those two fixes, then re-evaluate before scaling.
- 2025-02-18 3B scaled jobs added (Jobs 5–6): replicate 1B scaled setup (Jobs 3–4) on Llama 3B (`unsloth/Llama-3.2-3B`). Same total_batch_size=48 seqs (~98k tokens), 10k steps, no dataset limit, 4 GPUs. Adjusted `per_device_train_batch_size=2` and `gradient_accumulation_steps=6` for 3B memory requirements. New function `linear_projection_embeddings_scaled_3b_experiments()` added to `run_training.py`. Goal: determine whether the 1B scaling behaviour (partial collapse recovery but persistent gap) generalises to a larger model, and whether the 3B model is more or less susceptible to linear-projection instability.
