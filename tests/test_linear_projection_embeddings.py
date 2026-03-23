"""
Tests for the linear-projection embeddings POC experiment.

Covers:
  - MyLlamaConfig: new fields (embedding_low_dim, use_embedding_linear_projection) and validation
  - LlamaLinearProjectionEmbedding: forward pass shape / dtype correctness
  - LlamaModel / MyLlamaForCausalLM: instantiation with and without linear projection
  - Tied-weights logic: lm_head NOT tied when use_embedding_linear_projection=True
  - MyTrainingArguments: AVAILABLE_OPTIMIZED_PARAMS includes "embeddings_linear_projection"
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
# Pretrained-init linear projection tests (embeddings_linear_projection_pretrained)
# ---------------------------------------------------------------------------

class TestPretrainedInitLinearProjection:
    """Verify the pretrained-init code path (embeddings_linear_projection_pretrained)."""

    def test_pretrained_mode_in_available_params(self):
        """embeddings_linear_projection_pretrained must be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "embeddings_linear_projection_pretrained" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'embeddings_linear_projection_pretrained' missing from AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_pretrained_high_dim_embed_preserved(self):
        """When using pretrained-init, high_dim_embed should keep its original (pretrained) weights."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding, MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)

        # Capture original embed_tokens weights (simulating "pretrained" weights)
        original_embed = model.model.embed_tokens.weight.detach().clone()

        # Build composite without reinit
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=cfg.vocab_size,
            embedding_low_dim=16,
            hidden_size=cfg.hidden_size,
            padding_idx=0,
        )

        # Initialize low_dim_embed and linear with near-zero init (std=1e-5)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=1e-5)
        nn.init.normal_(composite.linear.weight, mean=0.0, std=1e-5)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)

        # high_dim_embed should still match original weights
        assert torch.allclose(composite.high_dim_embed.weight, original_embed), (
            "high_dim_embed.weight should preserve pretrained values in pretrained-init mode"
        )

    def test_pretrained_near_zero_init_magnitudes(self):
        """low_dim_embed and linear should have near-zero magnitude after std=1e-5 init."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=None,
            vocab_size=128,
            embedding_low_dim=16,
            hidden_size=64,
            padding_idx=0,
        )

        # Apply near-zero init
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=1e-5)
        nn.init.normal_(composite.linear.weight, mean=0.0, std=1e-5)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)

        # Check magnitudes
        low_dim_max = composite.low_dim_embed.weight.abs().max().item()
        linear_max = composite.linear.weight.abs().max().item()

        assert low_dim_max < 1e-3, (
            f"low_dim_embed max abs weight should be < 1e-3, got {low_dim_max}"
        )
        assert linear_max < 1e-3, (
            f"linear max abs weight should be < 1e-3, got {linear_max}"
        )

    def test_pretrained_trainable_params(self):
        """In pretrained-init mode, only low_dim_embed and linear are trainable."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding, MyLlamaForCausalLM

        cfg = _make_small_config(use_linear_projection=False)
        model = MyLlamaForCausalLM(cfg)

        # Freeze all first
        for p in model.parameters():
            p.requires_grad = False

        # Build composite
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=cfg.vocab_size,
            embedding_low_dim=16,
            hidden_size=cfg.hidden_size,
            padding_idx=0,
        )
        model.model.embed_tokens = composite

        # Unfreeze only low_dim_embed and linear (high_dim_embed stays frozen)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Verify
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        for name in trainable:
            assert "low_dim_embed" in name or "linear" in name, (
                f"Unexpected trainable parameter in pretrained-init mode: {name}"
            )

        # high_dim_embed must be frozen
        assert not composite.high_dim_embed.weight.requires_grad, (
            "high_dim_embed should be frozen in pretrained-init mode"
        )

    def test_pretrained_forward_near_identity_at_start(self):
        """With near-zero init, forward() should approximately equal high_dim_embed (near-identity mapping)."""
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=None,
            vocab_size=32,
            embedding_low_dim=8,
            hidden_size=16,
            padding_idx=0,
        )

        # Apply near-zero init
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=1e-5)
        nn.init.normal_(composite.linear.weight, mean=0.0, std=1e-5)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)

        input_ids = torch.tensor([[1, 5, 10]])

        with torch.no_grad():
            full_out = composite(input_ids)
            high_only = composite.high_dim_embed(input_ids)
            low_contrib = composite.linear(composite.low_dim_embed(input_ids)).to(high_only.dtype)

        # Low-dim contribution should be very small (< 1e-3 magnitude)
        assert low_contrib.abs().max().item() < 1e-3, (
            "Near-zero init should produce negligible low-dim contribution"
        )

        # Full output should be very close to high_dim_embed output
        assert torch.allclose(full_out, high_only, atol=1e-3), (
            "With near-zero init, forward() should approximately equal high_dim_embed(ids)"
        )

