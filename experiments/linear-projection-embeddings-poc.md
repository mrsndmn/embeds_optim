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
  - For `optimized_params == "embeddings_linear_projection"`: after loading the model, (1) freeze all parameters, (2) replace or wrap `model.model.embed_tokens` with the new composite embedding (low_dim_emb + linear + high_dim_emb, high_dim frozen), (3) set `lm_head.requires_grad = True`, and (4) set `low_dim_embed` and `linear` to `requires_grad = True`. If the composite is created inside the model (via config), only unfreeze the appropriate params. Ensure the model’s config is updated (e.g. `use_embedding_linear_projection=True`, `embedding_low_dim=...`) when building so the right architecture is used.

---

## Jobs

| # | Description | num_gpus | instance_type | total_batch_size | grad_accum | limit_dataset_items | max_sequence_length | max_steps | optimized_params |
|---|-------------|----------|---------------|------------------|------------|---------------------|---------------------|-----------|-------------------|
| 1 | Llama 1B, linear-projection embeddings + LM head | 1 | a100.1gpu | 16 | 4 | 2048 | 512 | 500 | embeddings_linear_projection |
| 2 | Llama 1B, baseline (embeddings + LM head only, no projection) | 1 | a100.1gpu | 16 | 4 | 2048 | 512 | 500 | embeddings,lm_head |

Model for both jobs: Llama 1B from `BASELINE_MODELS` (e.g. `unsloth/Llama-3.2-1B`). Job 2 uses existing `embeddings` and `lm_head` (comma-separated if supported, or add a combined mode `embeddings+lm_head` that freezes all except embed_tokens and lm_head) so we can compare vs linear-projection variant.

Implement in `scripts/jobs/run_training.py`: define an experiment group (e.g. `linear_projection_embeddings_poc_experiments()`) that appends two experiment_config entries with the above specs and the same hash-building pattern (model_checkpoint, limit_dataset_items, gradient_accumulation_steps, optimized_params, etc.), output_dir under `artifacts/experiments_in_progress/linear-projection-embeddings-poc/<model_slug>_<cmd_hash>`.

---

## Results

<!-- BEGIN GENERATED TABLES: replace this block with output of script that reads artifacts/experiments/.../evaluation/*.json -->

| checkpoint | arc | hellaswag | mmlu_pro |
| ---------- | --- | --------- | -------- |
| Llama-3.2-1B_806c0ae6 (linear_projection) | 48.38 | 29.64 | 6.40 |
| Llama-3.2-1B (original, untrained baseline) | 48.78 | 30.13 | 9.49 |
| Llama-3.2-3B (original, untrained baseline) | 58.77 | 44.40 | 11.80 |
| (baseline embeddings+lm_head fine-tune) | — | — | — |

<!-- END GENERATED TABLES -->

---

## Conclusions

**The linear-projection embedding POC did not improve over the pretrained baseline; it regressed on all three benchmarks.**

| benchmark | linear_projection (fine-tuned) | original 1B (no fine-tune) | delta |
|-----------|-------------------------------|---------------------------|-------|
| ARC | 48.38 | 48.78 | −0.40 |
| HellaSwag | 29.64 | 30.13 | −0.49 |
| MMLU-Pro | 6.40 | 9.49 | **−3.09** |

Key observations:
- The most severe drop is on **MMLU-Pro** (−3.09 pts, −33%), which tests factual / reasoning knowledge — suggesting that training on the limited dataset (2048 items, 512 tokens, 500 steps) caused some catastrophic forgetting or that the linear-projection path distorted the embedding space.
- ARC and HellaSwag losses are small (< 0.5) and could be within noise, but the direction is consistently negative.
- **Job 2 (baseline embeddings+lm_head fine-tune) evaluation is missing** — without it we cannot tell whether the regression is due to the linear-projection mechanism itself or simply due to fine-tuning on this small dataset. This is a critical gap.

**Recommended next steps:**
1. **Run Job 2 evaluation** (embeddings+lm_head baseline fine-tune, same data/steps) to isolate the effect of the projection architecture vs. the dataset.
2. **Reduce forgetting**: use a larger / more diverse dataset (≥ 16k items) or add a KL-divergence regularisation term against the frozen model's logits to prevent catastrophic forgetting.
3. **Lower the learning rate** for the linear-projection path (or sweep: 1e-4, 5e-4, 1e-3) — the Adam moments on a freshly initialised linear layer can cause large early updates that damage the frozen embedding's learned geometry.
4. **Zero-init the linear layer**: initialise `linear.weight ≈ 0` (or very small std) so the projection starts as a near-identity perturbation and grows gradually.
5. If Job 2 also regresses, the problem is the fine-tuning regime, not the projection, and the POC should be retried with better data / regularisation before drawing conclusions about the architecture.
6. If Job 2 performs on par with baseline and only the linear-projection variant regresses, the architecture or initialisation needs revisiting.

---

## Changelog / notes

- YYYY-MM-DD Plan created: POC for linear-projection embeddings (low_dim_emb + linear + high_dim_emb), Llama 1B, limited data, 1 GPU. No tokenizer changes.
- 2025-02-17 Results updated: linear-projection fine-tune regresses on all benchmarks vs untrained 1B baseline (ARC −0.40, HellaSwag −0.49, MMLU-Pro −3.09). Job 2 (embeddings+lm_head baseline) evaluation still missing. See Conclusions for next steps.
