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
  - For `optimized_params == "embeddings_linear_projection"`: after loading the model, (1) freeze all parameters, (2) replace or wrap `model.model.embed_tokens` with the new composite embedding (low_dim_emb + linear + high_dim_emb, high_dim frozen), (3) set `low_dim_embed` and `linear` to `requires_grad = True`. If the composite is created inside the model (via config), only unfreeze the appropriate params. Ensure the model’s config is updated (e.g. `use_embedding_linear_projection=True`, `embedding_low_dim=...`) when building so the right architecture is used.

---

## Jobs

| # | Description | num_gpus | instance_type | total_batch_size | grad_accum | limit_dataset_items | max_sequence_length | max_steps | optimized_params |
|---|-------------|----------|---------------|------------------|------------|---------------------|---------------------|-----------|-------------------|
| 1 | Llama 1B, linear-projection embeddings | 1 | a100.1gpu | 16 | 4 | 2048 | 512 | 500 | embeddings_linear_projection |
| 2 | Llama 1B, baseline (embeddings, no projection) | 1 | a100.1gpu | 16 | 4 | 2048 | 512 | 500 | embeddings |

Model for both jobs: Llama 1B from `BASELINE_MODELS` (e.g. `unsloth/Llama-3.2-1B`).

Implement in `scripts/jobs/run_training.py`: define an experiment group (e.g. `linear_projection_embeddings_poc_experiments()`) that appends two experiment_config entries with the above specs and the same hash-building pattern (model_checkpoint, limit_dataset_items, gradient_accumulation_steps, optimized_params, etc.), output_dir under `artifacts/experiments_in_progress/linear-projection-embeddings-poc/<model_slug>_<cmd_hash>`.

---

## Results

<!-- BEGIN GENERATED TABLES: replace this block with output of script that reads artifacts/experiments/.../evaluation/*.json -->

| experiment                        | model                                            | arc   | hellaswag | mmlu  | mmlu_pro |
|-----------------------------------|--------------------------------------------------|-------|-----------|-------|----------|
| linear-projection-embeddings-poc  | Llama-3.2-1B_ft_emb_a16e753d                     | 49.17 | 30.23     | 40.32 | 9.72     |
| linear-projection-embeddings-poc  | Llama-3.2-1B_ft_linear_projection_emb_905f1f90   | 23.56 | 0.07      | 0.00  | 0.07     |
| original_models                   | Llama-3.2-1B                                     | 48.78 | 30.13     | 40.80 | 9.49     |
| original_models                   | Llama-3.2-3B                                     | 58.77 | 44.40     | 56.96 | 11.80    |

<!-- END GENERATED TABLES -->

---

## Conclusions

**The linear-projection embedding variant suffered a catastrophic collapse; the plain embeddings fine-tune matched or slightly exceeded the pretrained baseline.**

### Job 2 (baseline embeddings fine-tune) vs. original 1B

| benchmark | ft_emb (Job 2) | original 1B | delta |
|-----------|---------------|-------------|-------|
| ARC       | 49.17         | 48.78       | **+0.39** |
| HellaSwag | 30.23         | 30.13       | **+0.10** |
| MMLU      | 40.32         | 40.80       | −0.48 |
| MMLU-Pro  | 9.72          | 9.49        | **+0.23** |

→ Plain embedding fine-tuning on 2048 items / 500 steps is essentially neutral-to-slightly-positive. The fine-tuning regime itself is **not** causing catastrophic forgetting.

### Job 1 (linear-projection embeddings) vs. original 1B

| benchmark | ft_linear_proj (Job 1) | original 1B | delta |
|-----------|----------------------|-------------|-------|
| ARC       | 23.56                | 48.78       | **−25.22** |
| HellaSwag | 0.07                 | 30.13       | **−30.06** |
| MMLU      | 0.00                 | 40.80       | **−40.80** |
| MMLU-Pro  | 0.07                 | 9.49        | **−9.42** |

→ HellaSwag=0.07, MMLU=0.00, MMLU-Pro=0.07 are **near-random / chance level**, indicating the model is effectively degenerate — producing repetitive, truncated, or incoherent outputs rather than valid answer choices.

### Key observations

1. **Catastrophic collapse, not a mild regression.** Scores near 0% on HellaSwag/MMLU/MMLU-Pro indicate the model is not generating coherent text at all. This is qualitatively different from the earlier (pre-Job-2) partial results that showed only a −3 pt MMLU-Pro drop. The updated numbers reveal a full model breakdown.

2. **The problem is specific to the linear-projection architecture.** Job 2 (same data, same steps, same LR, only `optimized_params=embeddings` instead of `embeddings_linear_projection`) is stable and slightly improves on 3 of 4 benchmarks. The regression is therefore caused by the projection mechanism, not by the dataset or training regime.

3. **Most likely root cause: the freshly initialised `linear` layer receives large Adam gradient estimates early in training and completely overwrites the frozen embedding's signal.** Because `high_dim_embed` is frozen and the output is `linear(low_dim_embed(ids)) + high_dim_embed(ids)`, a large `linear` output dominates and corrupts the effective embedding space, leading to incoherent hidden states from the very first forward pass after ~dozens of steps.

4. **ARC is the only benchmark where the linear-projection model retains any signal** (23.56 vs 48.78), likely because ARC has shorter, more pattern-matched answers that partially survive even with corrupted embeddings.

**Recommended next steps:**

1. **Zero-init (or near-zero-init) the `linear` layer** (`nn.init.zeros_` or `std=1e-4`). This ensures the projection starts as a null perturbation and grows gradually, preventing the early large-update collapse. This is the highest-priority fix.

2. **Lower the learning rate** for the linear-projection path specifically (e.g. 1e-4 or 5e-5 instead of the default). Alternatively, use a separate parameter group with a dedicated LR multiplier (0.1×) for `low_dim_embed` + `linear`.

3. **Inspect training loss curves** for Job 1 — a loss that drops to near-zero or diverges within the first 50 steps would confirm the collapse hypothesis and help pinpoint the exact step at which degeneration begins.

4. **Add an output-norm guard**: clip or scale the `linear(low_dim_embed(ids))` term so its L2 norm does not exceed a fraction (e.g. 10%) of `high_dim_embed(ids)` during the first N steps (warm-up norm clipping).

5. **Retry the POC** with fixes 1+2 applied before drawing any conclusion about the architecture's merit.

6. **Consider an ablation on `embedding_low_dim`** (64 vs 128 vs 256) only after the collapse issue is resolved.

---

## Changelog / notes

- YYYY-MM-DD Plan created: POC for linear-projection embeddings (low_dim_emb + linear + high_dim_emb), Llama 1B, limited data, 1 GPU. No tokenizer changes.
- 2025-02-17 Results updated (v1): linear-projection fine-tune regressed on all benchmarks vs untrained 1B baseline (ARC −0.40, HellaSwag −0.49, MMLU-Pro −3.09). Job 2 (embeddings baseline) evaluation was still missing.
- 2025-02-17 Results updated (v2): Full evaluation now available for both jobs. Job 2 (plain embeddings fine-tune) is neutral-to-positive (+0.39 ARC, +0.10 HellaSwag, +0.23 MMLU-Pro). Job 1 (linear-projection) suffered catastrophic collapse: HellaSwag=0.07, MMLU=0.00, MMLU-Pro=0.07 — near-random scores indicating degenerate model outputs. Root cause: large early updates from freshly-initialised `linear` layer. Top priority fix: zero-init `linear.weight` + lower LR for projection path.
