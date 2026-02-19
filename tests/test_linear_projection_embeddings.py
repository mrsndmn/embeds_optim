"""
Tests for the linear-projection embeddings POC experiment.

Covers:
  - MyLlamaConfig: new fields (embedding_low_dim, use_embedding_linear_projection) and validation
  - LlamaLinearProjectionEmbedding: forward pass shape / dtype correctness
  - LlamaModel / MyLlamaForCausalLM: instantiation with and without linear projection
  - Tied-weights logic: lm_head NOT tied when use_embedding_linear_projection=True
  - MyTrainingArguments: AVAILABLE_OPTIMIZED_PARAMS includes "embeddings_linear_projection"
  - run_training.py: linear_projection_embeddings_poc_experiments() returns valid configs
"""

import hashlib

import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_small_config(use_linear_projection=False, embedding_low_dim=16):
    """Return a minimal MyLlamaConfig suitable for CPU tests."""
    from my.models.llama.configuration_llama import MyLlamaConfig

    return MyLlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        use_embedding_linear_projection=use_linear_projection,
        embedding_low_dim=embedding_low_dim if use_linear_projection else None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


# ---------------------------------------------------------------------------
# configuration_llama.py tests
# ---------------------------------------------------------------------------

class TestMyLlamaConfig:
    def test_import(self):
        from my.models.llama.configuration_llama import MyLlamaConfig  # noqa: F401

    def test_default_values(self):
        from my.models.llama.configuration_llama import MyLlamaConfig

        cfg = MyLlamaConfig()
        assert cfg.use_embedding_linear_projection is False
        assert cfg.embedding_low_dim is None

    def test_linear_projection_fields_stored(self):
        from my.models.llama.configuration_llama import MyLlamaConfig

        cfg = MyLlamaConfig(use_embedding_linear_projection=True, embedding_low_dim=64)
        assert cfg.use_embedding_linear_projection is True
        assert cfg.embedding_low_dim == 64

    def test_linear_projection_requires_low_dim(self):
        """use_embedding_linear_projection=True without embedding_low_dim must raise."""
        from my.models.llama.configuration_llama import MyLlamaConfig

        with pytest.raises(ValueError, match="embedding_low_dim"):
            MyLlamaConfig(use_embedding_linear_projection=True, embedding_low_dim=None)

    def test_linear_projection_zero_low_dim_raises(self):
        from my.models.llama.configuration_llama import MyLlamaConfig

        with pytest.raises(ValueError, match="embedding_low_dim"):
            MyLlamaConfig(use_embedding_linear_projection=True, embedding_low_dim=0)

    def test_no_projection_no_requirement(self):
        """Without linear projection, embedding_low_dim can remain None without error."""
        from my.models.llama.configuration_llama import MyLlamaConfig

        cfg = MyLlamaConfig(use_embedding_linear_projection=False, embedding_low_dim=None)
        assert cfg.embedding_low_dim is None

    def test_various_low_dim_values(self):
        from my.models.llama.configuration_llama import MyLlamaConfig

        for dim in (64, 128, 256):
            cfg = MyLlamaConfig(use_embedding_linear_projection=True, embedding_low_dim=dim)
            assert cfg.embedding_low_dim == dim


# ---------------------------------------------------------------------------
# LlamaLinearProjectionEmbedding tests
# ---------------------------------------------------------------------------

class TestLlamaLinearProjectionEmbedding:
    def test_import(self):
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding  # noqa: F401

    def _make_module(self, vocab_size=128, embedding_low_dim=16, hidden_size=64):
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        return LlamaLinearProjectionEmbedding(
            high_dim_embed=None,  # creates a fresh high_dim_embed internally
            vocab_size=vocab_size,
            embedding_low_dim=embedding_low_dim,
            hidden_size=hidden_size,
            padding_idx=0,
        )

    def test_output_shape(self):
        module = self._make_module()
        input_ids = torch.randint(1, 128, (2, 10))
        out = module(input_ids)
        assert out.shape == (2, 10, 64), f"Expected (2, 10, 64), got {out.shape}"

    def test_output_dtype_matches_high_dim(self):
        """Output dtype should match high_dim_embed dtype (float32 by default on CPU)."""
        module = self._make_module()
        input_ids = torch.randint(1, 128, (1, 5))
        out = module(input_ids)
        # high_dim_embed is float32, so output should be float32
        assert out.dtype == torch.float32

    def test_forward_is_sum_of_high_and_low(self):
        """Verify forward = linear(low_dim_embed(ids)) + high_dim_embed(ids)."""
        module = self._make_module(vocab_size=32, embedding_low_dim=8, hidden_size=16)
        input_ids = torch.tensor([[3, 7, 11]])

        with torch.no_grad():
            high = module.high_dim_embed(input_ids)
            low_proj = module.linear(module.low_dim_embed(input_ids)).to(high.dtype)
            expected = low_proj + high
            got = module(input_ids)

        assert torch.allclose(got, expected), "Forward output does not match expected sum"

    def test_sub_modules_exist(self):
        module = self._make_module()
        assert hasattr(module, "high_dim_embed"), "Missing high_dim_embed"
        assert hasattr(module, "low_dim_embed"), "Missing low_dim_embed"
        assert hasattr(module, "linear"), "Missing linear"

    def test_high_dim_passed_in_is_used(self):
        """When high_dim_embed is provided, the module should use it (not create a new one)."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        existing = nn.Embedding(128, 64, padding_idx=0)
        module = LlamaLinearProjectionEmbedding(
            high_dim_embed=existing,
            vocab_size=128,
            embedding_low_dim=16,
            hidden_size=64,
            padding_idx=0,
        )
        assert module.high_dim_embed is existing

    def test_low_dim_shape(self):
        module = self._make_module(vocab_size=50, embedding_low_dim=8, hidden_size=32)
        assert module.low_dim_embed.weight.shape == (50, 8)

    def test_linear_shape(self):
        module = self._make_module(vocab_size=50, embedding_low_dim=8, hidden_size=32)
        assert module.linear.weight.shape == (32, 8)

    def test_requires_grad_default(self):
        """By default all sub-parameters should require grad (freshly created module)."""
        module = self._make_module()
        for name, p in module.named_parameters():
            assert p.requires_grad, f"Parameter {name} should require grad by default"


# ---------------------------------------------------------------------------
# LlamaModel instantiation tests (no GPU / no checkpoint needed)
# ---------------------------------------------------------------------------

class TestLlamaModelLinearProjection:
    def test_embed_tokens_type_standard(self):
        """Without use_embedding_linear_projection, embed_tokens is a plain nn.Embedding."""
        from my.models.llama.modeling_llama import LlamaModel

        cfg = _make_small_config(use_linear_projection=False)
        model = LlamaModel(cfg)
        assert isinstance(model.embed_tokens, nn.Embedding), (
            f"Expected nn.Embedding, got {type(model.embed_tokens)}"
        )

    def test_embed_tokens_type_linear_projection(self):
        """With use_embedding_linear_projection, embed_tokens is LlamaLinearProjectionEmbedding."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding, LlamaModel

        cfg = _make_small_config(use_linear_projection=True, embedding_low_dim=16)
        model = LlamaModel(cfg)
        assert isinstance(model.embed_tokens, LlamaLinearProjectionEmbedding), (
            f"Expected LlamaLinearProjectionEmbedding, got {type(model.embed_tokens)}"
        )

    def test_model_forward_standard(self):
        from my.models.llama.modeling_llama import LlamaModel

        cfg = _make_small_config(use_linear_projection=False)
        model = LlamaModel(cfg)
        model.eval()
        input_ids = torch.randint(1, 128, (1, 8))
        with torch.no_grad():
            out = model(input_ids=input_ids)
        assert out.last_hidden_state.shape == (1, 8, 64)

    def test_model_forward_linear_projection(self):
        from my.models.llama.modeling_llama import LlamaModel

        cfg = _make_small_config(use_linear_projection=True, embedding_low_dim=16)
        model = LlamaModel(cfg)
        model.eval()
        input_ids = torch.randint(1, 128, (1, 8))
        with torch.no_grad():
            out = model(input_ids=input_ids)
        assert out.last_hidden_state.shape == (1, 8, 64)


# ---------------------------------------------------------------------------
# MyLlamaForCausalLM tied-weights tests
# ---------------------------------------------------------------------------

class TestMyLlamaForCausalLMTiedWeights:
    def test_tied_weights_standard(self):
        """Without linear projection, _tied_weights_keys should map lm_head to embed_tokens."""
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)
        keys = model._tied_weights_keys
        # keys should be a non-empty dict/mapping
        assert keys, "Expected _tied_weights_keys to be non-empty for standard config"
        assert "lm_head.weight" in keys

    def test_tied_weights_linear_projection(self):
        """With linear projection, _tied_weights_keys should be empty (no tying)."""
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=True, embedding_low_dim=16)
        model = MyLlamaForCausalLM(cfg)
        keys = model._tied_weights_keys
        assert not keys, f"Expected empty _tied_weights_keys with linear projection, got: {keys}"

    def test_causal_lm_forward_linear_projection(self):
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=True, embedding_low_dim=16)
        model = MyLlamaForCausalLM(cfg)
        model.eval()
        input_ids = torch.randint(1, 128, (1, 8))
        with torch.no_grad():
            out = model(input_ids=input_ids, logits_to_keep=8)
        assert out.logits is not None
        assert out.logits.shape == (1, 8, 128)

    def test_causal_lm_forward_standard(self):
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)
        model.eval()
        input_ids = torch.randint(1, 128, (1, 8))
        with torch.no_grad():
            out = model(input_ids=input_ids, logits_to_keep=8)
        assert out.logits is not None
        assert out.logits.shape == (1, 8, 128)


# ---------------------------------------------------------------------------
# Trainer arguments tests
# ---------------------------------------------------------------------------

class TestTrainerArguments:
    def test_available_optimized_params_import(self):
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS  # noqa: F401

    def test_embeddings_linear_projection_in_available(self):
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "embeddings_linear_projection" in AVAILABLE_OPTIMIZED_PARAMS, (
            f"'embeddings_linear_projection' missing from AVAILABLE_OPTIMIZED_PARAMS: {AVAILABLE_OPTIMIZED_PARAMS}"
        )

    def test_all_expected_modes_present(self):
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        expected = {"full", "lora", "embeddings", "lm_head", "embeddings_lm_head", "embeddings_linear_projection"}
        missing = expected - set(AVAILABLE_OPTIMIZED_PARAMS)
        assert not missing, f"Missing modes: {missing}"

    def test_embedding_low_dim_default(self):
        """MyTrainingArguments should have embedding_low_dim with default 128."""
        from my.trainer.arguments import MyTrainingArguments

        # Use minimal required arg
        args = MyTrainingArguments(output_dir="/tmp/test_run")
        assert hasattr(args, "embedding_low_dim"), "MyTrainingArguments missing embedding_low_dim"
        assert args.embedding_low_dim == 128, f"Expected default 128, got {args.embedding_low_dim}"

    def test_optimized_params_default(self):
        from my.trainer.arguments import MyTrainingArguments

        args = MyTrainingArguments(output_dir="/tmp/test_run")
        assert args.optimized_params == "full"


# ---------------------------------------------------------------------------
# run_training.py experiment config tests
# ---------------------------------------------------------------------------

class TestRunTrainingExperimentConfigs:
    def test_function_importable(self):
        import importlib, sys
        # Make scripts importable by adding scripts/jobs to path temporarily
        import sys as _sys
        import os

        scripts_jobs = os.path.join(os.path.dirname(__file__), "..", "scripts", "jobs")
        scripts_jobs = os.path.abspath(scripts_jobs)

        # We import the function directly without executing __main__
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "run_training",
            os.path.join(scripts_jobs, "run_training.py"),
        )
        module = importlib.util.module_from_spec(spec)
        # We need to stub out mls to avoid import errors
        _stub_mls_if_needed()
        spec.loader.exec_module(module)
        assert hasattr(module, "linear_projection_embeddings_poc_experiments")

    def test_returns_two_configs(self):
        fn = _load_run_training_fn()
        configs = fn()
        assert len(configs) == 2, f"Expected 2 experiment configs, got {len(configs)}"

    def test_config_keys_present(self):
        fn = _load_run_training_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Config {i} missing keys: {missing}"

    def test_linear_projection_config_has_correct_params(self):
        fn = _load_run_training_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection" in c["args"]), None)
        assert lp_cfg is not None, "No config with 'embeddings_linear_projection' found"
        assert "--embedding_low_dim 128" in lp_cfg["args"]
        assert "--max_steps 500" in lp_cfg["args"]
        assert "--limit_dataset_items 2048" in lp_cfg["args"]

    def test_baseline_config_has_embeddings_param(self):
        fn = _load_run_training_fn()
        configs = fn()
        base_cfg = next((c for c in configs if "embeddings_linear_projection" not in c["args"]), None)
        assert base_cfg is not None, "No baseline (embeddings) config found"
        assert "--optimized_params embeddings" in base_cfg["args"]

    def test_output_dirs_are_distinct(self):
        fn = _load_run_training_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), f"Duplicate output_dirs detected: {dirs}"

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_run_training_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiment_group(self):
        fn = _load_run_training_fn()
        configs = fn()
        for cfg in configs:
            assert "linear-projection-embeddings-poc" in cfg["output_dir"]

    def test_cmd_hash_is_8_chars(self):
        fn = _load_run_training_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, f"Expected 8-char hash, got '{cfg['cmd_hash']}'"

    def test_cmd_hash_is_deterministic(self):
        """Calling the function twice should produce the same hashes."""
        fn = _load_run_training_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"]

    def test_instance_type(self):
        fn = _load_run_training_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.1gpu"

    def test_total_batch_size(self):
        """Verify per_device * grad_accum * num_gpus = total_batch_size."""
        fn = _load_run_training_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=2)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=8)
            # num_gpus=1 from instance_type a100.1gpu
            total = per_device * grad_accum * 1
            assert total == 16, f"Expected total_batch_size=16, got {total} (args: {args})"


# ---------------------------------------------------------------------------
# run_evaluation.py helper function tests
# ---------------------------------------------------------------------------

class TestRunEvaluationHelpers:
    def test_checkpoint_step_normal(self):
        from pathlib import Path
        fn = _load_checkpoint_step_fn()
        assert fn(Path("checkpoint-1000")) == 1000
        assert fn(Path("checkpoint-500")) == 500

    def test_checkpoint_step_non_checkpoint(self):
        from pathlib import Path
        fn = _load_checkpoint_step_fn()
        assert fn(Path("some-other-dir")) == -1

    def test_checkpoint_step_malformed(self):
        from pathlib import Path
        fn = _load_checkpoint_step_fn()
        assert fn(Path("checkpoint-abc")) == -1

    def test_filter_to_last_checkpoints_keeps_highest(self):
        from pathlib import Path
        fn_step = _load_checkpoint_step_fn()
        fn_filter = _load_filter_fn()

        # Simulate two checkpoints in the same parent
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmpdir:
            parent = Path(tmpdir) / "model_abc"
            parent.mkdir()
            (parent / "checkpoint-100").mkdir()
            (parent / "checkpoint-500").mkdir()
            checkpoints = [
                (parent / "checkpoint-100").resolve(),
                (parent / "checkpoint-500").resolve(),
            ]
            result = fn_filter(checkpoints)
            assert len(result) == 1
            assert result[0].name == "checkpoint-500"

    def test_filter_to_last_checkpoints_different_parents(self):
        from pathlib import Path
        fn_filter = _load_filter_fn()

        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "modelA"
            p2 = Path(tmpdir) / "modelB"
            p1.mkdir()
            p2.mkdir()
            (p1 / "checkpoint-200").mkdir()
            (p2 / "checkpoint-300").mkdir()
            checkpoints = [
                (p1 / "checkpoint-200").resolve(),
                (p2 / "checkpoint-300").resolve(),
            ]
            result = fn_filter(checkpoints)
            assert len(result) == 2

    def test_discover_checkpoints_empty_dir(self):
        import tempfile
        from pathlib import Path
        fn = _load_discover_checkpoints_fn()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = fn(Path(tmpdir))
        assert result == []

    def test_discover_checkpoints_finds_valid(self):
        import tempfile
        from pathlib import Path
        fn = _load_discover_checkpoints_fn()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "model" / "checkpoint-100"
            ckpt.mkdir(parents=True)
            (ckpt / "config.json").write_text("{}")
            result = fn(Path(tmpdir))
        assert len(result) == 1
        assert result[0].name == "checkpoint-100"

    def test_discover_checkpoints_skips_without_config(self):
        import tempfile
        from pathlib import Path
        fn = _load_discover_checkpoints_fn()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "model" / "checkpoint-100"
            ckpt.mkdir(parents=True)
            # No config.json
            result = fn(Path(tmpdir))
        assert result == []

    def test_discover_checkpoints_model_filter(self):
        import tempfile
        from pathlib import Path
        fn = _load_discover_checkpoints_fn()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_a = Path(tmpdir) / "modelA" / "checkpoint-100"
            ckpt_b = Path(tmpdir) / "modelB" / "checkpoint-200"
            ckpt_a.mkdir(parents=True)
            ckpt_b.mkdir(parents=True)
            (ckpt_a / "config.json").write_text("{}")
            (ckpt_b / "config.json").write_text("{}")
            result = fn(Path(tmpdir), model_filter="modelA")
        assert len(result) == 1
        assert "modelA" in str(result[0])


# ---------------------------------------------------------------------------
# Integration: build_model_tokenizer param-count sanity (no GPU, no checkpoint)
# ---------------------------------------------------------------------------

class TestBuildModelTokenizerParams:
    """Verify that trainable parameter counts are correct without a real checkpoint.

    We test the freeze/unfreeze logic by constructing a tiny model and calling
    the relevant code paths directly (without from_pretrained).
    """

    def _build_linear_projection_setup(self, embedding_low_dim=16):
        """Replicate the embeddings_linear_projection code path from build_model_tokenizer."""
        import torch.nn as nn
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding, MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)

        # Freeze everything
        for p in model.parameters():
            p.requires_grad = False

        # Replace embed_tokens
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=cfg.vocab_size,
            embedding_low_dim=embedding_low_dim,
            hidden_size=cfg.hidden_size,
            padding_idx=cfg.pad_token_id,
        )
        model.model.embed_tokens = composite

        # high_dim_embed remains frozen (as we called freeze_model before replacing)
        # Unfreeze low_dim_embed and linear
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        return model, composite, cfg, embedding_low_dim

    def test_only_low_dim_and_linear_are_trainable(self):
        model, composite, cfg, embedding_low_dim = self._build_linear_projection_setup()

        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        # All trainable params should belong to composite.low_dim_embed or composite.linear
        for name in trainable:
            assert "low_dim_embed" in name or "linear" in name, (
                f"Unexpected trainable parameter: {name}"
            )

    def test_high_dim_embed_is_frozen(self):
        model, composite, cfg, embedding_low_dim = self._build_linear_projection_setup()
        for p in composite.high_dim_embed.parameters():
            assert not p.requires_grad, "high_dim_embed should be frozen"

    def test_trainable_param_count(self):
        vocab_size = 128
        hidden_size = 64
        embedding_low_dim = 16

        model, composite, cfg, _ = self._build_linear_projection_setup(embedding_low_dim)
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        expected_low_dim = vocab_size * embedding_low_dim  # low_dim_embed.weight
        expected_linear = embedding_low_dim * hidden_size  # linear.weight (no bias by default)
        expected_linear_bias = hidden_size  # linear.bias
        expected = expected_low_dim + expected_linear + expected_linear_bias

        assert n_trainable == expected, (
            f"Expected {expected} trainable params, got {n_trainable}"
        )


# ---------------------------------------------------------------------------
# Utility: import helpers for scripts (avoids __main__ execution)
# ---------------------------------------------------------------------------

def _stub_mls_if_needed():
    """Stub the mls module so run_training.py can be imported without it installed."""
    import sys
    if "mls" not in sys.modules:
        from unittest.mock import MagicMock
        sys.modules["mls"] = MagicMock()
        sys.modules["mls.manager"] = MagicMock()
        sys.modules["mls.manager.job"] = MagicMock()
        sys.modules["mls.manager.job.utils"] = MagicMock()


def _load_run_training_module():
    import importlib.util, os, sys

    _stub_mls_if_needed()

    scripts_jobs = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts", "jobs")
    )
    spec = importlib.util.spec_from_file_location(
        "run_training",
        os.path.join(scripts_jobs, "run_training.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_run_training_fn():
    module = _load_run_training_module()
    return module.linear_projection_embeddings_poc_experiments


def _load_run_evaluation_module():
    import importlib.util, os, sys

    _stub_mls_if_needed()

    scripts_jobs = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts", "jobs")
    )
    spec = importlib.util.spec_from_file_location(
        "run_evaluation",
        os.path.join(scripts_jobs, "run_evaluation.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_checkpoint_step_fn():
    return _load_run_evaluation_module()._checkpoint_step


def _load_filter_fn():
    return _load_run_evaluation_module()._filter_to_last_checkpoints


def _load_discover_checkpoints_fn():
    return _load_run_evaluation_module()._discover_checkpoints


def _load_run_training_scaled_fn():
    module = _load_run_training_module()
    return module.linear_projection_embeddings_scaled_experiments


def _load_run_training_scaled_3b_fn():
    module = _load_run_training_module()
    return module.linear_projection_embeddings_scaled_3b_experiments


def _extract_int(args_str: str, flag: str, default: int) -> int:
    """Parse integer value for a CLI flag from an args string."""
    parts = args_str.split()
    for i, part in enumerate(parts):
        if part == flag and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                pass
    return default


# ---------------------------------------------------------------------------
# Scaled experiment config tests (linear_projection_embeddings_scaled_experiments)
# ---------------------------------------------------------------------------

class TestRunTrainingScaledExperimentConfigs:
    """Tests for the scaled (4-GPU, 10k steps, no dataset limit) experiment group."""

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "linear_projection_embeddings_scaled_experiments"), (
            "linear_projection_embeddings_scaled_experiments not found in run_training module"
        )

    def test_returns_two_configs(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        assert len(configs) == 2, f"Expected 2 scaled experiment configs, got {len(configs)}"

    def test_config_keys_present(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Scaled config {i} missing keys: {missing}"

    def test_linear_projection_config_present(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection" in c["args"]), None)
        assert lp_cfg is not None, "No scaled config with 'embeddings_linear_projection' found"

    def test_baseline_config_present(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        base_cfg = next((c for c in configs if "embeddings_linear_projection" not in c["args"]), None)
        assert base_cfg is not None, "No scaled baseline (embeddings) config found"
        assert "--optimized_params embeddings" in base_cfg["args"]

    def test_max_steps_10000(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 10000, f"Expected max_steps=10000, got {steps} (args: {cfg['args']})"

    def test_no_dataset_limit(self):
        """limit_dataset_items must be 0 (no limit) for the scaled experiment."""
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, f"Expected limit_dataset_items=0, got {limit} (args: {cfg['args']})"

    def test_sequence_length_2048(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 2048, f"Expected max_sequence_length=2048, got {seq_len}"

    def test_instance_type_4gpu(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.4gpu", (
                f"Expected instance_type='a100.4gpu', got '{cfg['instance_type']}'"
            )

    def test_num_gpus_4(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 4, (
                f"Expected num_gpus=4, got {cfg.get('num_gpus')}"
            )

    def test_total_batch_size_approx_100k_tokens(self):
        """per_device(4) * num_gpus(4) * grad_accum(3) = 48 seqs × 2048 tokens ≈ 98304."""
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=4)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=3)
            num_gpus = cfg.get("num_gpus", 4)
            total_seqs = per_device * grad_accum * num_gpus
            seq_len = _extract_int(args, "--max_sequence_length", default=2048)
            token_batch = total_seqs * seq_len
            assert total_seqs == 48, (
                f"Expected 48 sequences per batch, got {total_seqs} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus})"
            )
            assert token_batch == 98304, (
                f"Expected token_batch=98304, got {token_batch}"
            )

    def test_output_dirs_are_distinct(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), f"Duplicate output_dirs in scaled configs: {dirs}"

    def test_output_dirs_under_scaled_experiment_group(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert "linear-projection-embeddings-scaled" in cfg["output_dir"], (
                f"output_dir should reference 'linear-projection-embeddings-scaled': {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_poc_and_scaled_output_dirs_non_overlapping(self):
        """POC and scaled output dirs must be in different subdirectories."""
        poc_fn = _load_run_training_fn()
        scaled_fn = _load_run_training_scaled_fn()
        poc_dirs = {c["output_dir"] for c in poc_fn()}
        scaled_dirs = {c["output_dir"] for c in scaled_fn()}
        overlap = poc_dirs & scaled_dirs
        assert not overlap, f"POC and scaled output dirs overlap: {overlap}"

    def test_cmd_hash_is_8_chars(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, f"Expected 8-char hash, got '{cfg['cmd_hash']}'"

    def test_cmd_hash_is_deterministic(self):
        fn = _load_run_training_scaled_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"Scaled config hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_linear_projection_config_has_embedding_low_dim(self):
        fn = _load_run_training_scaled_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection" in c["args"]), None)
        assert lp_cfg is not None
        assert "--embedding_low_dim 128" in lp_cfg["args"], (
            f"Expected '--embedding_low_dim 128' in args: {lp_cfg['args']}"
        )


# ---------------------------------------------------------------------------
# Scaled 3B experiment config tests (linear_projection_embeddings_scaled_3b_experiments)
# ---------------------------------------------------------------------------

class TestRunTrainingScaled3bExperimentConfigs:
    """Tests for the 3B scaled (4-GPU, 10k steps, no dataset limit) experiment group."""

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "linear_projection_embeddings_scaled_3b_experiments"), (
            "linear_projection_embeddings_scaled_3b_experiments not found in run_training module"
        )

    def test_returns_two_configs(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        assert len(configs) == 2, f"Expected 2 scaled-3b experiment configs, got {len(configs)}"

    def test_config_keys_present(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Scaled-3B config {i} missing keys: {missing}"

    def test_linear_projection_config_present(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection" in c["args"]), None)
        assert lp_cfg is not None, "No 3B scaled config with 'embeddings_linear_projection' found"

    def test_baseline_config_present(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        base_cfg = next((c for c in configs if "embeddings_linear_projection" not in c["args"]), None)
        assert base_cfg is not None, "No 3B scaled baseline (embeddings) config found"
        assert "--optimized_params embeddings" in base_cfg["args"]

    def test_uses_llama_3b_model(self):
        """All configs must use the 3B model checkpoint."""
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert "3B" in cfg["args"] or "3b" in cfg["args"].lower(), (
                f"Expected 3B model in args: {cfg['args']}"
            )

    def test_max_steps_10000(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 10000, f"Expected max_steps=10000, got {steps} (args: {cfg['args']})"

    def test_no_dataset_limit(self):
        """limit_dataset_items must be 0 (no limit) for the 3B scaled experiment."""
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, f"Expected limit_dataset_items=0, got {limit} (args: {cfg['args']})"

    def test_sequence_length_2048(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 2048, f"Expected max_sequence_length=2048, got {seq_len}"

    def test_instance_type_4gpu(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.4gpu", (
                f"Expected instance_type='a100.4gpu', got '{cfg['instance_type']}'"
            )

    def test_num_gpus_4(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 4, (
                f"Expected num_gpus=4, got {cfg.get('num_gpus')}"
            )

    def test_per_device_batch_size_2(self):
        """Recommended per_device_train_batch_size for 3B is 2."""
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert per_device == 2, (
                f"Expected per_device_train_batch_size=2 for 3B model, got {per_device}"
            )

    def test_gradient_accumulation_steps_6(self):
        """gradient_accumulation_steps=6 maintains total_batch_size=48 with per_device=2, num_gpus=4."""
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert grad_accum == 6, (
                f"Expected gradient_accumulation_steps=6 for 3B model, got {grad_accum}"
            )

    def test_total_batch_size_approx_100k_tokens(self):
        """per_device(2) * num_gpus(4) * grad_accum(6) = 48 seqs × 2048 tokens ≈ 98304."""
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=2)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=6)
            num_gpus = cfg.get("num_gpus", 4)
            total_seqs = per_device * grad_accum * num_gpus
            seq_len = _extract_int(args, "--max_sequence_length", default=2048)
            token_batch = total_seqs * seq_len
            assert total_seqs == 48, (
                f"Expected 48 sequences per batch, got {total_seqs} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus})"
            )
            assert token_batch == 98304, (
                f"Expected token_batch=98304, got {token_batch}"
            )

    def test_output_dirs_are_distinct(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), f"Duplicate output_dirs in 3B scaled configs: {dirs}"

    def test_output_dirs_under_scaled_3b_experiment_group(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert "linear-projection-embeddings-scaled-3b" in cfg["output_dir"], (
                f"output_dir should reference 'linear-projection-embeddings-scaled-3b': {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_3b_and_scaled_1b_output_dirs_non_overlapping(self):
        """3B and 1B scaled output dirs must be in different subdirectories."""
        scaled_1b_fn = _load_run_training_scaled_fn()
        scaled_3b_fn = _load_run_training_scaled_3b_fn()
        scaled_1b_dirs = {c["output_dir"] for c in scaled_1b_fn()}
        scaled_3b_dirs = {c["output_dir"] for c in scaled_3b_fn()}
        overlap = scaled_1b_dirs & scaled_3b_dirs
        assert not overlap, f"1B scaled and 3B scaled output dirs overlap: {overlap}"

    def test_cmd_hash_is_8_chars(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, f"Expected 8-char hash, got '{cfg['cmd_hash']}'"

    def test_cmd_hash_is_deterministic(self):
        fn = _load_run_training_scaled_3b_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"3B scaled config hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_linear_projection_config_has_embedding_low_dim(self):
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection" in c["args"]), None)
        assert lp_cfg is not None
        assert "--embedding_low_dim 128" in lp_cfg["args"], (
            f"Expected '--embedding_low_dim 128' in args: {lp_cfg['args']}"
        )

    def test_experiment_slug_is_3b(self):
        """experiment_slug should distinguish 3B from 1B experiments."""
        fn = _load_run_training_scaled_3b_fn()
        configs = fn()
        for cfg in configs:
            assert "3b" in cfg["experiment_slug"].lower(), (
                f"experiment_slug should contain '3b', got: {cfg['experiment_slug']}"
            )


# ---------------------------------------------------------------------------
# Weight init ablation experiment config tests (Jobs 7-10)
# ---------------------------------------------------------------------------

def _load_run_training_init_ablation_fn():
    module = _load_run_training_module()
    return module.linear_projection_embeddings_init_ablation_experiments


class TestRunTrainingInitAblationExperimentConfigs:
    """Tests for the weight init ablation experiment group (Jobs 7-10).

    4 variants: (normal_1e-5 | zeros) x (wd=0.01 | wd=0.1)
    1 GPU, total_batch_size=128, max_steps=1000, warmup_steps=100
    """

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "linear_projection_embeddings_init_ablation_experiments"), (
            "linear_projection_embeddings_init_ablation_experiments not found in run_training module"
        )

    def test_returns_four_configs(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        assert len(configs) == 4, f"Expected 4 init ablation configs, got {len(configs)}"

    def test_config_keys_present(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Init ablation config {i} missing keys: {missing}"

    def test_all_configs_use_embeddings_linear_projection(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "--optimized_params embeddings_linear_projection" in cfg["args"], (
                f"Expected embeddings_linear_projection in args: {cfg['args']}"
            )

    def test_all_configs_use_1b_model(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "Llama-3.2-1B" in cfg["args"] or "1B" in cfg["args"], (
                f"Expected 1B model in args: {cfg['args']}"
            )

    def test_max_steps_1000(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 1000, f"Expected max_steps=1000, got {steps} (args: {cfg['args']})"

    def test_warmup_steps_100(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            warmup = _extract_int(cfg["args"], "--warmup_steps", default=-1)
            assert warmup == 100, f"Expected warmup_steps=100, got {warmup} (args: {cfg['args']})"

    def test_instance_type_1gpu(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.1gpu", (
                f"Expected instance_type='a100.1gpu', got '{cfg['instance_type']}'"
            )

    def test_num_gpus_1(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 1, (
                f"Expected num_gpus=1, got {cfg.get('num_gpus')}"
            )

    def test_total_batch_size_128(self):
        """per_device(4) * num_gpus(1) * grad_accum(32) = 128."""
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=-1)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=-1)
            num_gpus = cfg.get("num_gpus", 1)
            total = per_device * grad_accum * num_gpus
            assert total == 128, (
                f"Expected total_batch_size=128, got {total} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus})"
            )

    def test_per_device_batch_size_4(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert per_device == 4, f"Expected per_device_train_batch_size=4, got {per_device}"

    def test_gradient_accumulation_steps_32(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert grad_accum == 32, f"Expected gradient_accumulation_steps=32, got {grad_accum}"

    def test_sequence_length_512(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 512, f"Expected max_sequence_length=512, got {seq_len}"

    def test_no_dataset_limit(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, f"Expected limit_dataset_items=0, got {limit} (args: {cfg['args']})"

    def test_embedding_low_dim_128(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            low_dim = _extract_int(cfg["args"], "--embedding_low_dim", default=-1)
            assert low_dim == 128, f"Expected embedding_low_dim=128, got {low_dim}"

    def test_has_normal_1e5_variant(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        normal_cfgs = [c for c in configs if "--embedding_linear_proj_init normal_1e-5" in c["args"]]
        assert len(normal_cfgs) == 2, (
            f"Expected 2 configs with normal_1e-5 init (wd=0.01 and wd=0.1), got {len(normal_cfgs)}"
        )

    def test_has_zeros_variant(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        zeros_cfgs = [c for c in configs if "--embedding_linear_proj_init zeros" in c["args"]]
        assert len(zeros_cfgs) == 2, (
            f"Expected 2 configs with zeros init (wd=0.01 and wd=0.1), got {len(zeros_cfgs)}"
        )

    def test_has_default_weight_decay_variant(self):
        """Two configs should use the default weight_decay=0.01."""
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        wd_default_cfgs = [c for c in configs if "--weight_decay 0.01" in c["args"]]
        assert len(wd_default_cfgs) == 2, (
            f"Expected 2 configs with weight_decay=0.01, got {len(wd_default_cfgs)}"
        )

    def test_has_strong_weight_decay_variant(self):
        """Two configs should use weight_decay=0.1."""
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        wd_strong_cfgs = [c for c in configs if "--weight_decay 0.1" in c["args"]]
        assert len(wd_strong_cfgs) == 2, (
            f"Expected 2 configs with weight_decay=0.1, got {len(wd_strong_cfgs)}"
        )

    def test_output_dirs_are_distinct(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), f"Duplicate output_dirs in init ablation configs: {dirs}"

    def test_output_dirs_under_init_ablation_experiment_group(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "linear-projection-embeddings-init-ablation" in cfg["output_dir"], (
                f"output_dir should reference 'linear-projection-embeddings-init-ablation': {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_cmd_hash_is_8_chars(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, f"Expected 8-char hash, got '{cfg['cmd_hash']}'"

    def test_cmd_hash_is_deterministic(self):
        fn = _load_run_training_init_ablation_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"Init ablation config hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_cmd_hashes_match_expected(self):
        """Verify the 4 cmd_hashes match the slugs documented in the experiment plan."""
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        hashes = {c["cmd_hash"] for c in configs}
        expected_hashes = {"afe7df9f", "933c8868", "a4e6f1a5", "a1ca74fd"}
        assert hashes == expected_hashes, (
            f"Cmd hashes do not match experiment plan. Got: {hashes}, Expected: {expected_hashes}"
        )

    def test_all_configs_non_overlapping_with_poc(self):
        """Init ablation output dirs must not overlap with POC dirs."""
        poc_fn = _load_run_training_fn()
        ablation_fn = _load_run_training_init_ablation_fn()
        poc_dirs = {c["output_dir"] for c in poc_fn()}
        ablation_dirs = {c["output_dir"] for c in ablation_fn()}
        overlap = poc_dirs & ablation_dirs
        assert not overlap, f"POC and init ablation output dirs overlap: {overlap}"

    def test_experiment_slug(self):
        fn = _load_run_training_init_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "init_ablation" in cfg["experiment_slug"].lower(), (
                f"experiment_slug should contain 'init_ablation', got: {cfg['experiment_slug']}"
            )


# ---------------------------------------------------------------------------
# embedding_linear_proj_init argument tests
# ---------------------------------------------------------------------------

class TestEmbeddingLinearProjInitArgument:
    """Tests for the embedding_linear_proj_init field in MyTrainingArguments."""

    def test_field_exists(self):
        from my.trainer.arguments import MyTrainingArguments
        args = MyTrainingArguments(output_dir="/tmp/test_run")
        assert hasattr(args, "embedding_linear_proj_init"), (
            "MyTrainingArguments missing embedding_linear_proj_init field"
        )

    def test_default_is_default(self):
        from my.trainer.arguments import MyTrainingArguments
        args = MyTrainingArguments(output_dir="/tmp/test_run")
        assert args.embedding_linear_proj_init == "default", (
            f"Expected default 'default', got '{args.embedding_linear_proj_init}'"
        )

    def test_accepts_normal_1e5(self):
        from my.trainer.arguments import MyTrainingArguments
        args = MyTrainingArguments(output_dir="/tmp/test_run", embedding_linear_proj_init="normal_1e-5")
        assert args.embedding_linear_proj_init == "normal_1e-5"

    def test_accepts_zeros(self):
        from my.trainer.arguments import MyTrainingArguments
        args = MyTrainingArguments(output_dir="/tmp/test_run", embedding_linear_proj_init="zeros")
        assert args.embedding_linear_proj_init == "zeros"


# ---------------------------------------------------------------------------
# Linear projection weight init logic tests (no GPU, no checkpoint needed)
# ---------------------------------------------------------------------------

class TestLinearProjectionWeightInit:
    """Verify that the weight init logic in build_model_tokenizer.py works correctly.

    We exercise the initialisation code paths directly on a freshly-created
    LlamaLinearProjectionEmbedding, mirroring the logic in build_model_tokenizer.py.
    """

    def _make_composite(self, vocab_size=128, embedding_low_dim=16, hidden_size=64):
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding
        return LlamaLinearProjectionEmbedding(
            high_dim_embed=None,
            vocab_size=vocab_size,
            embedding_low_dim=embedding_low_dim,
            hidden_size=hidden_size,
            padding_idx=0,
        )

    def test_zeros_init_linear_weight(self):
        """After zeros init, linear.weight should be all-zero."""
        import torch.nn as nn
        composite = self._make_composite()
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        assert torch.all(composite.linear.weight == 0), "linear.weight should be all zeros after zeros init"
        if composite.linear.bias is not None:
            assert torch.all(composite.linear.bias == 0), "linear.bias should be all zeros after zeros init"

    def test_zeros_init_preserves_zero_contribution(self):
        """With zeros init, linear(low_dim_embed(ids)) should be exactly zero for any input."""
        import torch.nn as nn
        composite = self._make_composite(vocab_size=32, embedding_low_dim=8, hidden_size=16)
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        input_ids = torch.randint(0, 32, (2, 10))
        with torch.no_grad():
            low_contrib = composite.linear(composite.low_dim_embed(input_ids))
        assert torch.all(low_contrib == 0), (
            "low-dim contribution should be zero when linear is zeros-initialized"
        )

    def test_normal_1e5_init_linear_weight_magnitude(self):
        """After normal_1e-5 init, linear.weight values should be very small (< 1e-3)."""
        import torch.nn as nn
        composite = self._make_composite(vocab_size=128, embedding_low_dim=16, hidden_size=64)
        nn.init.normal_(composite.linear.weight, mean=0.0, std=1e-5)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        max_abs = composite.linear.weight.abs().max().item()
        assert max_abs < 1e-3, (
            f"After normal_1e-5 init, max abs weight should be < 1e-3, got {max_abs}"
        )

    def test_normal_1e5_init_bias_is_zero(self):
        """After normal_1e-5 init (as in build_model_tokenizer), bias should be zeroed."""
        import torch.nn as nn
        composite = self._make_composite()
        nn.init.normal_(composite.linear.weight, mean=0.0, std=1e-5)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
            assert torch.all(composite.linear.bias == 0), (
                "linear.bias should be zero after normal_1e-5 init"
            )

    def test_default_init_linear_weight_nonzero(self):
        """Default (kaiming-uniform) init should produce non-zero weights."""
        composite = self._make_composite()
        # Default PyTorch init — weights should not be all zero
        assert not torch.all(composite.linear.weight == 0), (
            "Default-initialized linear.weight should not be all zeros"
        )

    def test_zeros_init_output_equals_high_dim_only(self):
        """With zeros init, forward() output should match high_dim_embed output exactly."""
        import torch.nn as nn
        composite = self._make_composite(vocab_size=32, embedding_low_dim=8, hidden_size=16)
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        input_ids = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            full_out = composite(input_ids)
            high_only = composite.high_dim_embed(input_ids)
        assert torch.allclose(full_out, high_only), (
            "With zeros init, forward() should equal high_dim_embed(ids) exactly"
        )


# ---------------------------------------------------------------------------
# Scaled weight init ablation experiment config tests (Jobs 11-18)
# ---------------------------------------------------------------------------

def _load_run_training_init_ablation_scaled_fn():
    module = _load_run_training_module()
    return module.linear_projection_embeddings_init_ablation_scaled_experiments


class TestRunTrainingInitAblationScaledExperimentConfigs:
    """Tests for the scaled weight init ablation experiment group (Jobs 11–18).

    4 init variants × {Llama 1B, Llama 3B} = 8 configs total.
    4 GPUs, 10k steps, 1000 warmup steps, total_batch_size=128 for both model sizes.

    1B: per_device=4, grad_accum=8  → 4*4*8 = 128
    3B: per_device=2, grad_accum=16 → 2*4*16 = 128
    """

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "linear_projection_embeddings_init_ablation_scaled_experiments"), (
            "linear_projection_embeddings_init_ablation_scaled_experiments not found in run_training module"
        )

    def test_returns_eight_configs(self):
        """4 init variants × 2 models (1B, 3B) = 8 configs."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        assert len(configs) == 8, f"Expected 8 scaled init ablation configs, got {len(configs)}"

    def test_config_keys_present(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Scaled init ablation config {i} missing keys: {missing}"

    def test_all_configs_use_embeddings_linear_projection(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert "--optimized_params embeddings_linear_projection" in cfg["args"], (
                f"Expected embeddings_linear_projection in args: {cfg['args']}"
            )

    def test_four_configs_use_1b_model(self):
        """4 init variants for Llama 1B."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        configs_1b = [c for c in configs if "Llama-3.2-1B" in c["args"]]
        assert len(configs_1b) == 4, (
            f"Expected 4 configs for Llama 1B, got {len(configs_1b)}"
        )

    def test_four_configs_use_3b_model(self):
        """4 init variants for Llama 3B."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        configs_3b = [c for c in configs if "Llama-3.2-3B" in c["args"]]
        assert len(configs_3b) == 4, (
            f"Expected 4 configs for Llama 3B, got {len(configs_3b)}"
        )

    def test_max_steps_10000(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 10000, f"Expected max_steps=10000, got {steps} (args: {cfg['args']})"

    def test_warmup_steps_1000(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            warmup = _extract_int(cfg["args"], "--warmup_steps", default=-1)
            assert warmup == 1000, f"Expected warmup_steps=1000, got {warmup} (args: {cfg['args']})"

    def test_num_gpus_4(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 4, (
                f"Expected num_gpus=4, got {cfg.get('num_gpus')}"
            )

    def test_instance_type_4gpu(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.4gpu", (
                f"Expected instance_type='a100.4gpu', got '{cfg['instance_type']}'"
            )

    def test_sequence_length_512(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 512, f"Expected max_sequence_length=512, got {seq_len}"

    def test_no_dataset_limit(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, f"Expected limit_dataset_items=0, got {limit} (args: {cfg['args']})"

    def test_embedding_low_dim_128(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            low_dim = _extract_int(cfg["args"], "--embedding_low_dim", default=-1)
            assert low_dim == 128, f"Expected embedding_low_dim=128, got {low_dim}"

    def test_1b_per_device_batch_size_4(self):
        """Recommended per_device_train_batch_size for 1B is 4."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        configs_1b = [c for c in configs if "Llama-3.2-1B" in c["args"]]
        for cfg in configs_1b:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert per_device == 4, (
                f"Expected per_device_train_batch_size=4 for 1B model, got {per_device}"
            )

    def test_3b_per_device_batch_size_2(self):
        """Recommended per_device_train_batch_size for 3B is 2."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        configs_3b = [c for c in configs if "Llama-3.2-3B" in c["args"]]
        for cfg in configs_3b:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert per_device == 2, (
                f"Expected per_device_train_batch_size=2 for 3B model, got {per_device}"
            )

    def test_1b_gradient_accumulation_steps_8(self):
        """1B: grad_accum=8 → 4*4*8 = 128 total_batch_size."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        configs_1b = [c for c in configs if "Llama-3.2-1B" in c["args"]]
        for cfg in configs_1b:
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert grad_accum == 8, (
                f"Expected gradient_accumulation_steps=8 for 1B model, got {grad_accum}"
            )

    def test_3b_gradient_accumulation_steps_16(self):
        """3B: grad_accum=16 → 2*4*16 = 128 total_batch_size."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        configs_3b = [c for c in configs if "Llama-3.2-3B" in c["args"]]
        for cfg in configs_3b:
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert grad_accum == 16, (
                f"Expected gradient_accumulation_steps=16 for 3B model, got {grad_accum}"
            )

    def test_total_batch_size_128_for_all(self):
        """Both 1B and 3B should produce total_batch_size = 128."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=-1)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=-1)
            num_gpus = cfg.get("num_gpus", 4)
            total = per_device * grad_accum * num_gpus
            assert total == 128, (
                f"Expected total_batch_size=128, got {total} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus})"
            )

    def test_has_normal_1e5_variant_for_both_models(self):
        """Each model should have 2 configs with normal_1e-5 init (wd=0.01 and wd=0.1)."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        normal_cfgs = [c for c in configs if "--embedding_linear_proj_init normal_1e-5" in c["args"]]
        assert len(normal_cfgs) == 4, (
            f"Expected 4 configs with normal_1e-5 init (2 per model × 2 models), got {len(normal_cfgs)}"
        )

    def test_has_zeros_variant_for_both_models(self):
        """Each model should have 2 configs with zeros init (wd=0.01 and wd=0.1)."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        zeros_cfgs = [c for c in configs if "--embedding_linear_proj_init zeros" in c["args"]]
        assert len(zeros_cfgs) == 4, (
            f"Expected 4 configs with zeros init (2 per model × 2 models), got {len(zeros_cfgs)}"
        )

    def test_has_default_weight_decay_variant(self):
        """4 configs should use weight_decay=0.01 (2 inits × 2 models)."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        wd_default_cfgs = [c for c in configs if "--weight_decay 0.01" in c["args"]]
        assert len(wd_default_cfgs) == 4, (
            f"Expected 4 configs with weight_decay=0.01 (2 inits × 2 models), got {len(wd_default_cfgs)}"
        )

    def test_has_strong_weight_decay_variant(self):
        """4 configs should use weight_decay=0.1 (2 inits × 2 models)."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        wd_strong_cfgs = [c for c in configs if "--weight_decay 0.1" in c["args"]]
        assert len(wd_strong_cfgs) == 4, (
            f"Expected 4 configs with weight_decay=0.1 (2 inits × 2 models), got {len(wd_strong_cfgs)}"
        )

    def test_output_dirs_are_distinct(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), (
            f"Duplicate output_dirs in scaled init ablation configs: {dirs}"
        )

    def test_output_dirs_under_init_ablation_scaled_experiment_group(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert "linear-projection-embeddings-init-ablation-scaled" in cfg["output_dir"], (
                f"output_dir should reference 'linear-projection-embeddings-init-ablation-scaled': "
                f"{cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_output_dirs_non_overlapping_with_poc_init_ablation(self):
        """Scaled init ablation dirs must not overlap with the POC init ablation dirs."""
        ablation_fn = _load_run_training_init_ablation_fn()
        scaled_fn = _load_run_training_init_ablation_scaled_fn()
        ablation_dirs = {c["output_dir"] for c in ablation_fn()}
        scaled_dirs = {c["output_dir"] for c in scaled_fn()}
        overlap = ablation_dirs & scaled_dirs
        assert not overlap, (
            f"POC init ablation and scaled init ablation output dirs overlap: {overlap}"
        )

    def test_cmd_hash_is_8_chars(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, f"Expected 8-char hash, got '{cfg['cmd_hash']}'"

    def test_cmd_hash_is_deterministic(self):
        fn = _load_run_training_init_ablation_scaled_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"Scaled init ablation hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_1b_cmd_hashes_match_expected(self):
        """Verify the 4 Llama 1B cmd_hashes match the slugs documented in the experiment plan."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        hashes_1b = {c["cmd_hash"] for c in configs if "Llama-3.2-1B" in c["args"]}
        expected_1b = {"dda725d4", "8ab4dd26", "1ca51b12", "6408ceae"}
        assert hashes_1b == expected_1b, (
            f"1B scaled ablation cmd hashes do not match experiment plan. "
            f"Got: {hashes_1b}, Expected: {expected_1b}"
        )

    def test_3b_cmd_hashes_match_expected(self):
        """Verify the 4 Llama 3B cmd_hashes match the slugs documented in the experiment plan."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        hashes_3b = {c["cmd_hash"] for c in configs if "Llama-3.2-3B" in c["args"]}
        expected_3b = {"bf01246c", "10f13975", "e14526c2", "eee40cae"}
        assert hashes_3b == expected_3b, (
            f"3B scaled ablation cmd hashes do not match experiment plan. "
            f"Got: {hashes_3b}, Expected: {expected_3b}"
        )

    def test_experiment_slug_is_scaled(self):
        """experiment_slug should reference scaled ablation."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            slug = cfg["experiment_slug"].lower()
            assert "scaled" in slug, (
                f"experiment_slug should contain 'scaled', got: {cfg['experiment_slug']}"
            )

    def test_experiment_slug_contains_init_ablation(self):
        """experiment_slug should reference init_ablation."""
        fn = _load_run_training_init_ablation_scaled_fn()
        configs = fn()
        for cfg in configs:
            slug = cfg["experiment_slug"].lower()
            assert "init_ablation" in slug, (
                f"experiment_slug should contain 'init_ablation', got: {cfg['experiment_slug']}"
            )

    def test_scaled_warmup_longer_than_poc_warmup(self):
        """Scaled run uses 1000 warmup steps vs 100 for POC ablation — verify the difference."""
        poc_fn = _load_run_training_init_ablation_fn()
        scaled_fn = _load_run_training_init_ablation_scaled_fn()
        poc_configs = poc_fn()
        scaled_configs = scaled_fn()
        for poc_cfg in poc_configs:
            poc_warmup = _extract_int(poc_cfg["args"], "--warmup_steps", default=-1)
            assert poc_warmup == 100
        for sc_cfg in scaled_configs:
            sc_warmup = _extract_int(sc_cfg["args"], "--warmup_steps", default=-1)
            assert sc_warmup == 1000
            assert sc_warmup > poc_warmup

    def test_scaled_max_steps_longer_than_poc(self):
        """Scaled run uses 10k steps vs 1k for POC ablation."""
        poc_fn = _load_run_training_init_ablation_fn()
        scaled_fn = _load_run_training_init_ablation_scaled_fn()
        poc_steps = _extract_int(poc_fn()[0]["args"], "--max_steps", default=-1)
        scaled_steps = _extract_int(scaled_fn()[0]["args"], "--max_steps", default=-1)
        assert poc_steps == 1000
        assert scaled_steps == 10000
        assert scaled_steps > poc_steps


# ---------------------------------------------------------------------------
# Random reinit embeddings experiment config tests (Jobs 19-20)
# ---------------------------------------------------------------------------

def _load_random_reinit_fn():
    module = _load_run_training_module()
    return module.random_reinit_embeddings_experiments


class TestRunTrainingRandomReinitExperimentConfigs:
    """Tests for the random reinit embeddings experiment group (Jobs 19–20).

    2 variants on Llama 1B, 8 GPU, 10k steps, 1000 warmup steps.
    total_batch_size = per_device(4) * num_gpus(8) * grad_accum(4) = 128.

    Job 19: embeddings_linear_projection_reinit — reinit both embedding tables, kaiming-uniform linear, wd=0.1
    Job 20: embeddings_reinit — reinit embed_tokens only (no projection), wd=0.01
    """

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "random_reinit_embeddings_experiments"), (
            "random_reinit_embeddings_experiments not found in run_training module"
        )

    def test_returns_two_configs(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        assert len(configs) == 2, f"Expected 2 random reinit configs, got {len(configs)}"

    def test_config_keys_present(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Random reinit config {i} missing keys: {missing}"

    def test_has_linear_projection_reinit_variant(self):
        """Job 19: embeddings_linear_projection_reinit variant must be present."""
        fn = _load_random_reinit_fn()
        configs = fn()
        lp_reinit = [c for c in configs if "embeddings_linear_projection_reinit" in c["args"]]
        assert len(lp_reinit) == 1, (
            f"Expected 1 config with embeddings_linear_projection_reinit, got {len(lp_reinit)}"
        )

    def test_has_embeddings_reinit_variant(self):
        """Job 20: embeddings_reinit variant must be present."""
        fn = _load_random_reinit_fn()
        configs = fn()
        reinit_only = [c for c in configs if "--optimized_params embeddings_reinit" in c["args"]]
        assert len(reinit_only) == 1, (
            f"Expected 1 config with embeddings_reinit, got {len(reinit_only)}"
        )

    def test_all_configs_use_1b_model(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert "Llama-3.2-1B" in cfg["args"] or "1B" in cfg["args"], (
                f"Expected 1B model in args: {cfg['args']}"
            )

    def test_max_steps_10000(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 10000, f"Expected max_steps=10000, got {steps} (args: {cfg['args']})"

    def test_warmup_steps_1000(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            warmup = _extract_int(cfg["args"], "--warmup_steps", default=-1)
            assert warmup == 1000, f"Expected warmup_steps=1000, got {warmup} (args: {cfg['args']})"

    def test_num_gpus_8(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 8, (
                f"Expected num_gpus=8, got {cfg.get('num_gpus')}"
            )

    def test_instance_type_8gpu(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.8gpu", (
                f"Expected instance_type='a100.8gpu', got '{cfg['instance_type']}'"
            )

    def test_sequence_length_512(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 512, f"Expected max_sequence_length=512, got {seq_len}"

    def test_per_device_batch_size_4(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert per_device == 4, f"Expected per_device_train_batch_size=4, got {per_device}"

    def test_gradient_accumulation_steps_4(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert grad_accum == 4, f"Expected gradient_accumulation_steps=4, got {grad_accum}"

    def test_total_batch_size_128(self):
        """per_device(4) * num_gpus(8) * grad_accum(4) = 128."""
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=-1)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=-1)
            num_gpus = cfg.get("num_gpus", 8)
            total = per_device * grad_accum * num_gpus
            assert total == 128, (
                f"Expected total_batch_size=128, got {total} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus})"
            )

    def test_no_dataset_limit(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, f"Expected limit_dataset_items=0, got {limit} (args: {cfg['args']})"

    def test_linear_projection_reinit_has_embedding_low_dim(self):
        """Job 19 (embeddings_linear_projection_reinit) must have --embedding_low_dim 128."""
        fn = _load_random_reinit_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection_reinit" in c["args"]), None)
        assert lp_cfg is not None
        assert "--embedding_low_dim 128" in lp_cfg["args"], (
            f"Expected '--embedding_low_dim 128' in args: {lp_cfg['args']}"
        )

    def test_linear_projection_reinit_has_weight_decay_01(self):
        """Job 19 (embeddings_linear_projection_reinit) must use weight_decay=0.1."""
        fn = _load_random_reinit_fn()
        configs = fn()
        lp_cfg = next((c for c in configs if "embeddings_linear_projection_reinit" in c["args"]), None)
        assert lp_cfg is not None
        assert "--weight_decay 0.1" in lp_cfg["args"], (
            f"Expected '--weight_decay 0.1' in args: {lp_cfg['args']}"
        )

    def test_embeddings_reinit_no_projection_args(self):
        """Job 20 (embeddings_reinit) should NOT have embedding_low_dim."""
        fn = _load_random_reinit_fn()
        configs = fn()
        reinit_cfg = next((c for c in configs if "--optimized_params embeddings_reinit" in c["args"]), None)
        assert reinit_cfg is not None
        assert "--embedding_low_dim" not in reinit_cfg["args"], (
            f"embeddings_reinit should not have embedding_low_dim: {reinit_cfg['args']}"
        )

    def test_output_dirs_are_distinct(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), f"Duplicate output_dirs in random reinit configs: {dirs}"

    def test_output_dirs_under_random_reinit_experiment_group(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert "random-reinit-embeddings" in cfg["output_dir"], (
                f"output_dir should reference 'random-reinit-embeddings': {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_cmd_hash_is_8_chars(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, f"Expected 8-char hash, got '{cfg['cmd_hash']}'"

    def test_cmd_hash_is_deterministic(self):
        fn = _load_random_reinit_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"Random reinit config hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_output_dirs_non_overlapping_with_init_ablation(self):
        """Random reinit output dirs must not overlap with init ablation dirs."""
        reinit_fn = _load_random_reinit_fn()
        ablation_fn = _load_run_training_init_ablation_fn()
        reinit_dirs = {c["output_dir"] for c in reinit_fn()}
        ablation_dirs = {c["output_dir"] for c in ablation_fn()}
        overlap = reinit_dirs & ablation_dirs
        assert not overlap, f"Random reinit and init ablation output dirs overlap: {overlap}"

    def test_experiment_slug(self):
        fn = _load_random_reinit_fn()
        configs = fn()
        for cfg in configs:
            assert "reinit" in cfg["experiment_slug"].lower(), (
                f"experiment_slug should contain 'reinit', got: {cfg['experiment_slug']}"
            )


# ---------------------------------------------------------------------------
# Random reinit code-path logic tests (no GPU, no checkpoint)
# ---------------------------------------------------------------------------

class TestRandomReinitCodePath:
    """Verify the reinit logic (used in build_model_tokenizer.py) on tiny models without
    loading a real checkpoint. Tests the mathematical correctness of the reinit strategy."""

    def _make_model_and_cfg(self):
        from my.models.llama.modeling_llama import MyLlamaForCausalLM
        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)
        return model, cfg

    def test_embeddings_reinit_std(self):
        """Reinitialising embed_tokens with normal(0, 1/sqrt(hidden_size)) gives the right std."""
        model, cfg = self._make_model_and_cfg()
        hidden_size = cfg.hidden_size  # 64 in _make_small_config
        std = hidden_size ** -0.5  # 1/8 = 0.125

        torch.manual_seed(42)
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        actual_std = model.model.embed_tokens.weight.std().item()
        # Should be within 30% of target std for a reasonably-sized weight matrix
        assert abs(actual_std - std) / std < 0.30, (
            f"Reinitialized embed_tokens std ({actual_std:.4f}) deviates too much from "
            f"target std ({std:.4f})"
        )

    def test_embeddings_reinit_mean_near_zero(self):
        """After normal(0, std) reinit, the mean of embed_tokens should be near zero."""
        model, cfg = self._make_model_and_cfg()
        hidden_size = cfg.hidden_size
        std = hidden_size ** -0.5
        torch.manual_seed(42)
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)
        mean = model.model.embed_tokens.weight.mean().item()
        assert abs(mean) < 0.05, (
            f"After reinit, embed_tokens mean should be near zero, got {mean:.6f}"
        )

    def test_embeddings_linear_projection_reinit_both_tables(self):
        """Both low_dim_embed and high_dim_embed should have small std after reinit."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding
        cfg = _make_small_config(use_linear_projection=False)
        hidden_size = cfg.hidden_size  # 64
        std = hidden_size ** -0.5

        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=None,
            vocab_size=cfg.vocab_size,
            embedding_low_dim=16,
            hidden_size=hidden_size,
            padding_idx=0,
        )

        torch.manual_seed(42)
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        for name, table in [("high_dim_embed", composite.high_dim_embed),
                             ("low_dim_embed", composite.low_dim_embed)]:
            actual_std = table.weight.std().item()
            assert abs(actual_std - std) / std < 0.30, (
                f"{name} reinitialized std ({actual_std:.4f}) deviates too much from "
                f"target std ({std:.4f})"
            )

    def test_embeddings_reinit_requires_grad_after_unfreeze(self):
        """After freeze + reinit + unfreeze of embed_tokens, only embed_tokens should be trainable."""
        model, cfg = self._make_model_and_cfg()
        hidden_size = cfg.hidden_size
        std = hidden_size ** -0.5

        # Freeze everything (simulating build_model_tokenizer logic)
        for p in model.parameters():
            p.requires_grad = False

        # Reinit and unfreeze embed_tokens
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True

        # Only embed_tokens params should be trainable
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        for name in trainable:
            assert "embed_tokens" in name, (
                f"Unexpected trainable parameter after embeddings_reinit: {name}"
            )

    def test_embeddings_linear_projection_reinit_trainable_params(self):
        """After reinit, only low_dim_embed and linear should be trainable (high_dim_embed frozen)."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding, MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)
        hidden_size = cfg.hidden_size
        std = hidden_size ** -0.5

        # Freeze all first
        for p in model.parameters():
            p.requires_grad = False

        # Build composite and reinit
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=cfg.vocab_size,
            embedding_low_dim=16,
            hidden_size=hidden_size,
            padding_idx=0,
        )
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        model.model.embed_tokens = composite

        # Unfreeze only low_dim_embed and linear (not high_dim_embed)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Verify
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        for name in trainable:
            assert "low_dim_embed" in name or "linear" in name, (
                f"Unexpected trainable parameter after embeddings_linear_projection_reinit: {name}"
            )
        # high_dim_embed must remain frozen
        assert not composite.high_dim_embed.weight.requires_grad, (
            "high_dim_embed should remain frozen after embeddings_linear_projection_reinit"
        )

    def test_new_optimized_params_modes_in_available(self):
        """embeddings_reinit and embeddings_linear_projection_reinit must be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "embeddings_reinit" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'embeddings_reinit' missing from AVAILABLE_OPTIMIZED_PARAMS"
        )
        assert "embeddings_linear_projection_reinit" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'embeddings_linear_projection_reinit' missing from AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_lm_head_not_corrupted_by_high_dim_embed_reinit(self):
        """lm_head.weight must be untied (cloned) BEFORE high_dim_embed is reinitialised.

        Regression test for a bug where _untie_lm_head_embeds was called after
        nn.init.normal_(composite.high_dim_embed.weight, ...), which silently
        corrupted lm_head.weight because it shared the same tensor storage at that point.
        """
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding, MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)
        hidden_size = cfg.hidden_size
        std = hidden_size ** -0.5

        # Capture lm_head weights before any reinit
        lm_head_before = model.lm_head.weight.detach().clone()

        # Simulate the correct build_model_tokenizer order:
        # 1. Build composite
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=cfg.vocab_size,
            embedding_low_dim=16,
            hidden_size=hidden_size,
            padding_idx=0,
        )
        # 2. Assign + untie BEFORE reinit (the correct order after the bug fix)
        model.model.embed_tokens = composite
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())

        # 3. Reinit embedding tables
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        # lm_head.weight should still match the pre-reinit snapshot
        assert torch.allclose(model.lm_head.weight, lm_head_before), (
            "lm_head.weight was corrupted by reinit of high_dim_embed. "
            "_untie_lm_head_embeds must be called BEFORE nn.init.normal_ on high_dim_embed."
        )


# ---------------------------------------------------------------------------
# Random reinit + low-dim projection ablation experiment config tests (Jobs 21-24)
# ---------------------------------------------------------------------------

def _load_random_reinit_low_dim_ablation_fn():
    module = _load_run_training_module()
    return module.random_reinit_embeddings_low_dim_ablation_experiments


class TestRunTrainingRandomReinitLowDimAblationExperimentConfigs:
    """Tests for the random reinit + low-dim ablation experiment group (Jobs 21–24).

    4 variants on Llama 1B, 8 GPU, 50k steps, seq_len=2048, 1000 warmup steps.
    total_batch_size = per_device(4) * num_gpus(8) * grad_accum(4) = 128.

    Jobs 21–23: embeddings_linear_projection_reinit with embedding_low_dim ∈ {128, 256, 512}, wd=0.1
    Job 24:     embeddings_reinit (no projection), wd=0.01 default
    """

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "random_reinit_embeddings_low_dim_ablation_experiments"), (
            "random_reinit_embeddings_low_dim_ablation_experiments not found in run_training module"
        )

    def test_returns_four_configs(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        assert len(configs) == 4, (
            f"Expected 4 random reinit low-dim ablation configs (Jobs 21–24), got {len(configs)}"
        )

    def test_config_keys_present(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"Low-dim ablation config {i} missing keys: {missing}"

    def test_has_three_linear_projection_reinit_variants(self):
        """Jobs 21–23: three configs with embeddings_linear_projection_reinit."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        lp_reinit = [c for c in configs if "embeddings_linear_projection_reinit" in c["args"]]
        assert len(lp_reinit) == 3, (
            f"Expected 3 configs with embeddings_linear_projection_reinit (one per low_dim), got {len(lp_reinit)}"
        )

    def test_has_embeddings_reinit_variant(self):
        """Job 24: one config with embeddings_reinit (no projection)."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        reinit_only = [c for c in configs if "--optimized_params embeddings_reinit" in c["args"]]
        assert len(reinit_only) == 1, (
            f"Expected 1 config with embeddings_reinit, got {len(reinit_only)}"
        )

    def test_low_dim_128_variant_present(self):
        """Job 21: embedding_low_dim=128 variant must be present."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        match = [c for c in configs
                 if "embeddings_linear_projection_reinit" in c["args"]
                 and "--embedding_low_dim 128" in c["args"]]
        assert len(match) == 1, (
            f"Expected 1 config with embeddings_linear_projection_reinit + low_dim=128, got {len(match)}"
        )

    def test_low_dim_256_variant_present(self):
        """Job 22: embedding_low_dim=256 variant must be present."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        match = [c for c in configs
                 if "embeddings_linear_projection_reinit" in c["args"]
                 and "--embedding_low_dim 256" in c["args"]]
        assert len(match) == 1, (
            f"Expected 1 config with embeddings_linear_projection_reinit + low_dim=256, got {len(match)}"
        )

    def test_low_dim_512_variant_present(self):
        """Job 23: embedding_low_dim=512 variant must be present."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        match = [c for c in configs
                 if "embeddings_linear_projection_reinit" in c["args"]
                 and "--embedding_low_dim 512" in c["args"]]
        assert len(match) == 1, (
            f"Expected 1 config with embeddings_linear_projection_reinit + low_dim=512, got {len(match)}"
        )

    def test_all_configs_use_1b_model(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "Llama-3.2-1B" in cfg["args"] or "Llama-3.2-1B" in cfg["description"], (
                f"All low-dim ablation jobs should use Llama 1B: {cfg['description']}"
            )

    def test_max_steps_50000(self):
        """Jobs 21–24 run for 50k steps (5× longer than the random reinit Jobs 19–20)."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 50000, (
                f"Expected max_steps=50000, got {steps} in: {cfg['description']}"
            )

    def test_warmup_steps_1000(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            warmup = _extract_int(cfg["args"], "--warmup_steps", default=-1)
            assert warmup == 1000, (
                f"Expected warmup_steps=1000, got {warmup} in: {cfg['description']}"
            )

    def test_sequence_length_2048(self):
        """max_sequence_length upgraded from 512 (Jobs 19–20) to 2048 (Jobs 21–24)."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 2048, (
                f"Expected max_sequence_length=2048, got {seq_len} in: {cfg['description']}"
            )

    def test_num_gpus_8(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 8, (
                f"Expected num_gpus=8, got {cfg.get('num_gpus')} in: {cfg['description']}"
            )

    def test_instance_type_8gpu(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("instance_type") == "a100.8gpu", (
                f"Expected instance_type=a100.8gpu, got {cfg.get('instance_type')} in: {cfg['description']}"
            )

    def test_per_device_batch_size_4(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            bs = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert bs == 4, (
                f"Expected per_device_train_batch_size=4, got {bs} in: {cfg['description']}"
            )

    def test_gradient_accumulation_steps_4(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            ga = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert ga == 4, (
                f"Expected gradient_accumulation_steps=4, got {ga} in: {cfg['description']}"
            )

    def test_total_batch_size_128(self):
        """per_device(4) * num_gpus(8) * grad_accum(4) = 128 sequences."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=4)
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=4)
            num_gpus = cfg.get("num_gpus", 8)
            total_seqs = per_device * grad_accum * num_gpus
            assert total_seqs == 128, (
                f"Expected total_batch_size=128 sequences, got {total_seqs} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus}) "
                f"in: {cfg['description']}"
            )

    def test_no_dataset_limit(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, (
                f"Expected limit_dataset_items=0 (no limit), got {limit} in: {cfg['description']}"
            )

    def test_lp_reinit_variants_have_weight_decay_01(self):
        """Jobs 21–23: embeddings_linear_projection_reinit must use weight_decay=0.1."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        lp_reinit = [c for c in configs if "embeddings_linear_projection_reinit" in c["args"]]
        for cfg in lp_reinit:
            assert "--weight_decay 0.1" in cfg["args"], (
                f"Expected --weight_decay 0.1 in linear projection reinit config: {cfg['args']}"
            )

    def test_reinit_only_variant_no_weight_decay_override(self):
        """Job 24: embeddings_reinit should not specify --weight_decay 0.1 (uses default 0.01)."""
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        reinit_only = [c for c in configs if "--optimized_params embeddings_reinit" in c["args"]]
        assert len(reinit_only) == 1
        assert "--weight_decay 0.1" not in reinit_only[0]["args"], (
            f"embeddings_reinit (Job 24) should use default weight_decay (not 0.1): {reinit_only[0]['args']}"
        )

    def test_output_dirs_are_distinct(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), (
            f"Duplicate output_dirs in low-dim ablation configs: {dirs}"
        )

    def test_output_dirs_under_low_dim_ablation_experiment_group(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "random-reinit-embeddings-low-dim-ablation" in cfg["output_dir"], (
                f"output_dir should reference 'random-reinit-embeddings-low-dim-ablation': {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"output_dir should be under experiments_in_progress: {cfg['output_dir']}"
            )

    def test_output_dirs_non_overlapping_with_random_reinit_group(self):
        """Jobs 21–24 output dirs must not overlap with Jobs 19–20."""
        low_dim_fn = _load_random_reinit_low_dim_ablation_fn()
        reinit_fn = _load_random_reinit_fn()
        low_dim_dirs = {c["output_dir"] for c in low_dim_fn()}
        reinit_dirs = {c["output_dir"] for c in reinit_fn()}
        overlap = low_dim_dirs & reinit_dirs
        assert not overlap, (
            f"Low-dim ablation (Jobs 21–24) and random reinit (Jobs 19–20) output dirs overlap: {overlap}"
        )

    def test_cmd_hash_is_8_chars(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, (
                f"Expected 8-char hash, got '{cfg['cmd_hash']}' in: {cfg['description']}"
            )

    def test_cmd_hash_is_deterministic(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"Low-dim ablation config hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_cmd_hashes_match_expected(self):
        """Pin the expected hashes from the experiment plan (Jobs 21–24)."""
        expected_hashes = {
            "f2996e83",  # Job 21: low_dim=128
            "490a41c8",  # Job 22: low_dim=256
            "1619a574",  # Job 23: low_dim=512
            "e67d1b8a",  # Job 24: reinit only
        }
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        actual_hashes = {c["cmd_hash"] for c in configs}
        assert actual_hashes == expected_hashes, (
            f"Expected cmd hashes {expected_hashes}, got {actual_hashes}. "
            "If args changed, update the experiment plan and the expected hashes here."
        )

    def test_experiment_slug_contains_low_dim_ablation(self):
        fn = _load_random_reinit_low_dim_ablation_fn()
        configs = fn()
        for cfg in configs:
            assert "low_dim" in cfg["experiment_slug"].lower() or "ablation" in cfg["experiment_slug"].lower(), (
                f"experiment_slug should reference ablation/low_dim: {cfg['experiment_slug']}"
            )

    def test_low_dim_ablation_max_steps_longer_than_random_reinit(self):
        """Jobs 21–24 (50k steps) must run longer than Jobs 19–20 (10k steps)."""
        low_dim_fn = _load_random_reinit_low_dim_ablation_fn()
        reinit_fn = _load_random_reinit_fn()
        low_dim_steps = _extract_int(low_dim_fn()[0]["args"], "--max_steps", default=-1)
        reinit_steps = _extract_int(reinit_fn()[0]["args"], "--max_steps", default=-1)
        assert low_dim_steps > reinit_steps, (
            f"Jobs 21–24 max_steps ({low_dim_steps}) should exceed Jobs 19–20 max_steps ({reinit_steps})"
        )

    def test_low_dim_ablation_seq_len_longer_than_random_reinit(self):
        """Jobs 21–24 (seq_len=2048) must use longer context than Jobs 19–20 (seq_len=512)."""
        low_dim_fn = _load_random_reinit_low_dim_ablation_fn()
        reinit_fn = _load_random_reinit_fn()
        low_dim_seq_len = _extract_int(low_dim_fn()[0]["args"], "--max_sequence_length", default=-1)
        reinit_seq_len = _extract_int(reinit_fn()[0]["args"], "--max_sequence_length", default=-1)
        assert low_dim_seq_len > reinit_seq_len, (
            f"Jobs 21–24 seq_len ({low_dim_seq_len}) should exceed Jobs 19–20 seq_len ({reinit_seq_len})"
        )


# ---------------------------------------------------------------------------
# 128k token batch low-dim ablation experiment config tests
# (random_reinit_embeddings_low_dim_ablation_128k_experiments — Jobs 25–28)
# ---------------------------------------------------------------------------

def _load_random_reinit_low_dim_ablation_128k_fn():
    module = _load_run_training_module()
    return module.random_reinit_embeddings_low_dim_ablation_128k_experiments


class TestRunTrainingRandomReinitLowDimAblation128kExperimentConfigs:
    """Tests for the random reinit low-dim ablation at ~128k token batch (Jobs 25–28).

    Same as Jobs 21–24 but with halved global token batch size:
      gradient_accumulation_steps = 2  (vs 4 in Jobs 21–24)
      total_batch_size = 4 × 8 × 2 = 64 sequences × 2048 tokens ≈ 131 072 tokens

    10 evenly-spaced checkpoints: save_steps = 5000.
    """

    def test_function_importable(self):
        module = _load_run_training_module()
        assert hasattr(module, "random_reinit_embeddings_low_dim_ablation_128k_experiments"), (
            "random_reinit_embeddings_low_dim_ablation_128k_experiments not found in run_training module"
        )

    def test_returns_four_configs(self):
        """Jobs 25–28: 3 linear_projection_reinit variants + 1 embeddings_reinit = 4 configs."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        assert len(configs) == 4, (
            f"Expected 4 configs (low-dim ablation 128k), got {len(configs)}"
        )

    def test_config_keys_present(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug"}
        for i, cfg in enumerate(configs):
            missing = required_keys - set(cfg.keys())
            assert not missing, f"128k config {i} missing keys: {missing}"

    def test_has_three_linear_projection_reinit_variants(self):
        """Jobs 25–27: three configs with embeddings_linear_projection_reinit."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        lp_reinit = [c for c in configs if "embeddings_linear_projection_reinit" in c["args"]]
        assert len(lp_reinit) == 3, (
            f"Expected 3 embeddings_linear_projection_reinit configs, got {len(lp_reinit)}"
        )

    def test_has_embeddings_reinit_variant(self):
        """Job 28: one config with embeddings_reinit (no projection)."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        reinit_only = [c for c in configs if "--optimized_params embeddings_reinit" in c["args"]]
        assert len(reinit_only) == 1, (
            f"Expected 1 embeddings_reinit config, got {len(reinit_only)}"
        )

    def test_low_dim_128_variant_present(self):
        """Job 25: embedding_low_dim=128 variant must be present."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        match = [c for c in configs
                 if "embeddings_linear_projection_reinit" in c["args"]
                 and "--embedding_low_dim 128" in c["args"]]
        assert len(match) == 1, f"Expected 1 config with low_dim=128, got {len(match)}"

    def test_low_dim_256_variant_present(self):
        """Job 26: embedding_low_dim=256 variant must be present."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        match = [c for c in configs
                 if "embeddings_linear_projection_reinit" in c["args"]
                 and "--embedding_low_dim 256" in c["args"]]
        assert len(match) == 1, f"Expected 1 config with low_dim=256, got {len(match)}"

    def test_low_dim_512_variant_present(self):
        """Job 27: embedding_low_dim=512 variant must be present."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        match = [c for c in configs
                 if "embeddings_linear_projection_reinit" in c["args"]
                 and "--embedding_low_dim 512" in c["args"]]
        assert len(match) == 1, f"Expected 1 config with low_dim=512, got {len(match)}"

    def test_all_configs_use_1b_model(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert "Llama-3.2-1B" in cfg["args"], (
                f"Expected Llama-3.2-1B in args, got: {cfg['args']}"
            )

    def test_max_steps_50000(self):
        """Jobs 25–28 run for 50k steps."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            steps = _extract_int(cfg["args"], "--max_steps", default=-1)
            assert steps == 50000, f"Expected max_steps=50000, got {steps} (args: {cfg['args']})"

    def test_warmup_steps_1000(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            warmup = _extract_int(cfg["args"], "--warmup_steps", default=-1)
            assert warmup == 1000, f"Expected warmup_steps=1000, got {warmup} (args: {cfg['args']})"

    def test_sequence_length_2048(self):
        """max_sequence_length=2048 (same as Jobs 21–24)."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            seq_len = _extract_int(cfg["args"], "--max_sequence_length", default=-1)
            assert seq_len == 2048, f"Expected max_sequence_length=2048, got {seq_len}"

    def test_num_gpus_8(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert cfg.get("num_gpus") == 8, (
                f"Expected num_gpus=8, got {cfg.get('num_gpus')}"
            )

    def test_instance_type_8gpu(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert cfg["instance_type"] == "a100.8gpu", (
                f"Expected instance_type='a100.8gpu', got '{cfg['instance_type']}'"
            )

    def test_per_device_batch_size_4(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            per_device = _extract_int(cfg["args"], "--per_device_train_batch_size", default=-1)
            assert per_device == 4, f"Expected per_device_train_batch_size=4, got {per_device}"

    def test_gradient_accumulation_steps_2(self):
        """KEY DIFFERENCE from Jobs 21–24: grad_accum=2 (not 4) to halve the token batch."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            grad_accum = _extract_int(cfg["args"], "--gradient_accumulation_steps", default=-1)
            assert grad_accum == 2, (
                f"Expected gradient_accumulation_steps=2, got {grad_accum} (args: {cfg['args']})"
            )

    def test_total_batch_size_64_sequences(self):
        """per_device(4) * num_gpus(8) * grad_accum(2) = 64 sequences."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=4)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=2)
            num_gpus = cfg.get("num_gpus", 8)
            total_seqs = per_device * grad_accum * num_gpus
            assert total_seqs == 64, (
                f"Expected 64 sequences per batch, got {total_seqs} "
                f"(per_device={per_device}, grad_accum={grad_accum}, num_gpus={num_gpus})"
            )

    def test_token_batch_approx_128k(self):
        """64 sequences × 2048 tokens = 131 072 ≈ 128k tokens."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            args = cfg["args"]
            per_device = _extract_int(args, "--per_device_train_batch_size", default=4)
            grad_accum = _extract_int(args, "--gradient_accumulation_steps", default=2)
            num_gpus = cfg.get("num_gpus", 8)
            seq_len = _extract_int(args, "--max_sequence_length", default=2048)
            total_seqs = per_device * grad_accum * num_gpus
            token_batch = total_seqs * seq_len
            assert token_batch == 131072, (
                f"Expected token_batch=131072 (~128k), got {token_batch}"
            )

    def test_save_steps_5000(self):
        """10 evenly-spaced checkpoints over 50k steps: save_steps=5000."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            save_steps = _extract_int(cfg["args"], "--save_steps", default=-1)
            assert save_steps == 5000, (
                f"Expected save_steps=5000, got {save_steps} (args: {cfg['args']})"
            )

    def test_no_dataset_limit(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            limit = _extract_int(cfg["args"], "--limit_dataset_items", default=-1)
            assert limit == 0, f"Expected limit_dataset_items=0, got {limit} (args: {cfg['args']})"

    def test_lp_reinit_variants_have_weight_decay_01(self):
        """Jobs 25–27: embeddings_linear_projection_reinit must use weight_decay=0.1."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        lp_reinit = [c for c in configs if "embeddings_linear_projection_reinit" in c["args"]]
        for cfg in lp_reinit:
            assert "--weight_decay 0.1" in cfg["args"], (
                f"Expected --weight_decay 0.1 in lp_reinit config: {cfg['args']}"
            )

    def test_reinit_only_variant_no_weight_decay_override(self):
        """Job 28: embeddings_reinit should not specify --weight_decay 0.1 (uses default 0.01)."""
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        reinit_only = [c for c in configs if "--optimized_params embeddings_reinit" in c["args"]]
        assert len(reinit_only) == 1
        assert "--weight_decay 0.1" not in reinit_only[0]["args"], (
            f"embeddings_reinit config should not specify wd=0.1: {reinit_only[0]['args']}"
        )

    def test_output_dirs_are_distinct(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        dirs = [c["output_dir"] for c in configs]
        assert len(set(dirs)) == len(dirs), f"Duplicate output_dirs: {dirs}"

    def test_output_dirs_under_128k_experiment_group(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert "random-reinit-embeddings-low-dim-ablation-128k" in cfg["output_dir"], (
                f"Expected 'random-reinit-embeddings-low-dim-ablation-128k' in output_dir: {cfg['output_dir']}"
            )

    def test_output_dirs_under_experiments_in_progress(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert "experiments_in_progress" in cfg["output_dir"], (
                f"Expected 'experiments_in_progress' in output_dir: {cfg['output_dir']}"
            )

    def test_output_dirs_non_overlapping_with_262k_group(self):
        """Jobs 25–28 output dirs must not overlap with Jobs 21–24 (different grad_accum → different hashes)."""
        fn_128k = _load_random_reinit_low_dim_ablation_128k_fn()
        fn_262k = _load_random_reinit_low_dim_ablation_fn()
        dirs_128k = {c["output_dir"] for c in fn_128k()}
        dirs_262k = {c["output_dir"] for c in fn_262k()}
        overlap = dirs_128k & dirs_262k
        assert not overlap, f"128k and 262k experiment dirs overlap: {overlap}"

    def test_cmd_hash_is_8_chars(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert len(cfg["cmd_hash"]) == 8, (
                f"cmd_hash should be 8 chars, got '{cfg['cmd_hash']}'"
            )

    def test_cmd_hash_is_deterministic(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs1 = fn()
        configs2 = fn()
        for c1, c2 in zip(configs1, configs2):
            assert c1["cmd_hash"] == c2["cmd_hash"], (
                f"128k config hash not deterministic: {c1['cmd_hash']} vs {c2['cmd_hash']}"
            )

    def test_cmd_hashes_match_expected(self):
        """Pin the expected hashes for Jobs 25–28 (confirmed from dry-run output)."""
        expected_hashes = {
            "b8fe464d",  # Job 25: low_dim=128
            "1cf815cc",  # Job 26: low_dim=256
            "60379301",  # Job 27: low_dim=512
            "7f5a2fa6",  # Job 28: reinit only
        }
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        actual_hashes = {c["cmd_hash"] for c in configs}
        assert actual_hashes == expected_hashes, (
            f"Expected cmd hashes {expected_hashes}, got {actual_hashes}. "
            "If args changed, update the experiment plan and the expected hashes here."
        )

    def test_experiment_slug_contains_128k(self):
        fn = _load_random_reinit_low_dim_ablation_128k_fn()
        configs = fn()
        for cfg in configs:
            assert "128k" in cfg["experiment_slug"].lower(), (
                f"experiment_slug should reference 128k: {cfg['experiment_slug']}"
            )

    def test_128k_grad_accum_half_of_262k(self):
        """gradient_accumulation_steps=2 in 128k jobs vs 4 in 262k jobs (half the global token batch)."""
        fn_128k = _load_random_reinit_low_dim_ablation_128k_fn()
        fn_262k = _load_random_reinit_low_dim_ablation_fn()
        accum_128k = _extract_int(fn_128k()[0]["args"], "--gradient_accumulation_steps", default=-1)
        accum_262k = _extract_int(fn_262k()[0]["args"], "--gradient_accumulation_steps", default=-1)
        assert accum_128k == accum_262k // 2, (
            f"128k grad_accum ({accum_128k}) should be half of 262k grad_accum ({accum_262k})"
        )

    def test_128k_and_262k_same_max_steps(self):
        """Both groups run for 50k steps."""
        fn_128k = _load_random_reinit_low_dim_ablation_128k_fn()
        fn_262k = _load_random_reinit_low_dim_ablation_fn()
        steps_128k = _extract_int(fn_128k()[0]["args"], "--max_steps", default=-1)
        steps_262k = _extract_int(fn_262k()[0]["args"], "--max_steps", default=-1)
        assert steps_128k == steps_262k == 50000, (
            f"Both groups should have max_steps=50000, got 128k={steps_128k}, 262k={steps_262k}"
        )

    def test_128k_and_262k_same_seq_len(self):
        """Both groups use max_sequence_length=2048."""
        fn_128k = _load_random_reinit_low_dim_ablation_128k_fn()
        fn_262k = _load_random_reinit_low_dim_ablation_fn()
        seq_128k = _extract_int(fn_128k()[0]["args"], "--max_sequence_length", default=-1)
        seq_262k = _extract_int(fn_262k()[0]["args"], "--max_sequence_length", default=-1)
        assert seq_128k == seq_262k == 2048, (
            f"Both groups should have max_sequence_length=2048, got 128k={seq_128k}, 262k={seq_262k}"
        )
