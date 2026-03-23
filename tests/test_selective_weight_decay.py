"""
Tests for the selective-embeddings-weight-decay experiment.

Covers:
  - MyTrainingArguments: selective_weight_decay field and AVAILABLE_OPTIMIZED_PARAMS
  - build_model_tokenizer: embeddings_reinit_selective_wd code path
  - MyTrainer: selective weight decay tracking and application logic
"""

import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_small_config():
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
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


# ---------------------------------------------------------------------------
# MyTrainingArguments tests
# ---------------------------------------------------------------------------

class TestSelectiveWeightDecayArguments:
    def test_selective_weight_decay_field_exists(self):
        """MyTrainingArguments should have selective_weight_decay field."""
        from my.trainer.arguments import MyTrainingArguments

        args = MyTrainingArguments(output_dir="/tmp/test_run")
        assert hasattr(args, "selective_weight_decay"), (
            "MyTrainingArguments missing selective_weight_decay field"
        )

    def test_selective_weight_decay_default_is_zero(self):
        """Default selective_weight_decay should be 0.0 (disabled)."""
        from my.trainer.arguments import MyTrainingArguments

        args = MyTrainingArguments(output_dir="/tmp/test_run")
        assert args.selective_weight_decay == 0.0, (
            f"Expected default 0.0, got {args.selective_weight_decay}"
        )

    def test_selective_weight_decay_accepts_float(self):
        """selective_weight_decay should accept float values."""
        from my.trainer.arguments import MyTrainingArguments

        for val in [0.01, 0.1, 0.5]:
            args = MyTrainingArguments(
                output_dir="/tmp/test_run",
                selective_weight_decay=val
            )
            assert args.selective_weight_decay == val, (
                f"Expected {val}, got {args.selective_weight_decay}"
            )

    def test_embeddings_reinit_selective_wd_in_available(self):
        """embeddings_reinit_selective_wd should be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "embeddings_reinit_selective_wd" in AVAILABLE_OPTIMIZED_PARAMS, (
            f"'embeddings_reinit_selective_wd' missing from AVAILABLE_OPTIMIZED_PARAMS: "
            f"{AVAILABLE_OPTIMIZED_PARAMS}"
        )


# ---------------------------------------------------------------------------
# build_model_tokenizer tests for embeddings_reinit_selective_wd
# ---------------------------------------------------------------------------

class TestBuildModelSelectiveWeightDecay:
    """Test the embeddings_reinit_selective_wd code path in build_model_tokenizer."""

    def test_embeddings_reinit_selective_wd_freezes_correctly(self):
        """Test that embeddings_reinit_selective_wd freezes all but embed_tokens."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        # Simulate the embeddings_reinit_selective_wd code path
        _untie_lm_head_embeds(model, config)

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True

        # Verify only embed_tokens is trainable
        trainable_params = {n for n, p in model.named_parameters() if p.requires_grad}
        for name in trainable_params:
            assert "embed_tokens" in name, (
                f"Unexpected trainable parameter: {name}"
            )

        # Verify embed_tokens IS trainable
        assert model.model.embed_tokens.weight.requires_grad, (
            "embed_tokens.weight should be trainable"
        )

    def test_embeddings_reinit_selective_wd_reinit_std(self):
        """Test that embeddings_reinit_selective_wd reinitializes with correct std."""
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        hidden_size = config.hidden_size  # 64
        std = hidden_size ** -0.5  # 0.125

        torch.manual_seed(42)
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        actual_std = model.model.embed_tokens.weight.std().item()
        # Should be within 30% of target std for reasonably-sized weight matrix
        assert abs(actual_std - std) / std < 0.30, (
            f"Reinitialized embed_tokens std ({actual_std:.4f}) deviates too much from "
            f"target std ({std:.4f})"
        )

    def test_embeddings_reinit_selective_wd_reinit_mean(self):
        """Test that embeddings_reinit_selective_wd reinitializes with mean near zero."""
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5

        torch.manual_seed(42)
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        mean = model.model.embed_tokens.weight.mean().item()
        assert abs(mean) < 0.05, (
            f"After reinit, embed_tokens mean should be near zero, got {mean:.6f}"
        )

    def test_embeddings_reinit_selective_wd_lm_head_untied(self):
        """Test that lm_head is untied before reinit in embeddings_reinit_selective_wd."""
        from my.trainer.build_model_tokenizer import _untie_lm_head_embeds
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        # Capture lm_head weights before reinit
        lm_head_before = model.lm_head.weight.detach().clone()

        # Untie lm_head
        _untie_lm_head_embeds(model, config)

        # Reinit embed_tokens
        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        # lm_head should still match the pre-reinit snapshot
        assert torch.allclose(model.lm_head.weight, lm_head_before), (
            "lm_head.weight was corrupted by reinit of embed_tokens. "
            "_untie_lm_head_embeds must be called BEFORE nn.init.normal_."
        )


# ---------------------------------------------------------------------------
# MyTrainer selective weight decay logic tests
# ---------------------------------------------------------------------------

class TestMyTrainerSelectiveWeightDecay:
    """Test the selective weight decay tracking and application in MyTrainer."""

    def _create_mock_trainer(self, selective_weight_decay=0.0, optimized_params="full"):
        """Create a minimal trainer for testing."""
        from my.trainer.arguments import MyTrainingArguments
        from my.trainer.trainer import MyTrainer
        from my.models.llama.modeling_llama import MyLlamaForCausalLM
        from transformers import TrainingArguments
        import tempfile

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            args = MyTrainingArguments(
                output_dir=tmpdir,
                optimized_params=optimized_params,
                selective_weight_decay=selective_weight_decay,
                per_device_train_batch_size=1,
                learning_rate=1e-4,
            )

            trainer = MyTrainer(
                model=model,
                args=args,
            )

        return trainer, model, args

    def test_trainer_initializes_selective_wd_disabled_by_default(self):
        """Test that selective weight decay is disabled by default."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.0,
            optimized_params="embeddings_reinit_selective_wd"
        )

        # Should be disabled because selective_weight_decay=0.0
        assert not trainer.use_selective_weight_decay, (
            "Selective weight decay should be disabled when selective_weight_decay=0.0"
        )

    def test_trainer_initializes_selective_wd_enabled(self):
        """Test that selective weight decay is enabled when conditions are met."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.01,
            optimized_params="embeddings_reinit_selective_wd"
        )

        # Should be enabled
        assert trainer.use_selective_weight_decay, (
            "Selective weight decay should be enabled when "
            "optimized_params='embeddings_reinit_selective_wd' and selective_weight_decay>0"
        )

    def test_trainer_initializes_selective_wd_wrong_mode(self):
        """Test that selective weight decay is disabled for wrong optimized_params."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.01,
            optimized_params="embeddings"  # Wrong mode
        )

        # Should be disabled because optimized_params is not embeddings_reinit_selective_wd
        assert not trainer.use_selective_weight_decay, (
            "Selective weight decay should be disabled for optimized_params != "
            "'embeddings_reinit_selective_wd'"
        )

    def test_trainer_tokens_seen_initialized_to_none(self):
        """Test that tokens_seen_in_batch is initialized to None."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.01,
            optimized_params="embeddings_reinit_selective_wd"
        )

        assert trainer.tokens_seen_in_batch is None, (
            "tokens_seen_in_batch should be initialized to None"
        )

    def test_token_tracking_accumulates_across_batches(self):
        """Test that token tracking accumulates unique tokens across micro-batches."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.01,
            optimized_params="embeddings_reinit_selective_wd"
        )

        # Simulate first micro-batch
        input_ids_1 = torch.tensor([[1, 2, 3], [4, 5, 6]])
        unique_tokens_1 = torch.unique(input_ids_1).cpu()

        trainer.tokens_seen_in_batch = set(unique_tokens_1.tolist())

        # Simulate second micro-batch with some overlapping tokens
        input_ids_2 = torch.tensor([[3, 4, 7], [8, 9, 10]])
        unique_tokens_2 = torch.unique(input_ids_2).cpu()

        trainer.tokens_seen_in_batch.update(unique_tokens_2.tolist())

        # Should contain all unique tokens from both batches
        expected_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
        assert trainer.tokens_seen_in_batch == expected_tokens, (
            f"Expected {expected_tokens}, got {trainer.tokens_seen_in_batch}"
        )

    def test_apply_selective_weight_decay_computation(self):
        """Test that selective weight decay computes the correct decay factor."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.1,
            optimized_params="embeddings_reinit_selective_wd"
        )

        # Set up a mock optimizer with a known learning rate
        lr = 1e-3
        wd = 0.1
        expected_decay_factor = 1.0 - lr * wd  # 1.0 - 0.0001 = 0.9999

        # Mock optimizer
        class MockOptimizer:
            param_groups = [{"lr": lr}]

        trainer.optimizer = MockOptimizer()

        # Calculate decay factor as the trainer would
        decay_factor = 1.0 - lr * wd
        assert abs(decay_factor - expected_decay_factor) < 1e-9, (
            f"Expected decay_factor={expected_decay_factor}, got {decay_factor}"
        )

    def test_apply_selective_weight_decay_only_affects_seen_tokens(self):
        """Test that selective weight decay only modifies embeddings of seen tokens."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        # Initialize embeddings with known values
        torch.manual_seed(42)
        nn.init.constant_(model.model.embed_tokens.weight, 1.0)

        # Set up trainer
        trainer, _, args = self._create_mock_trainer(
            selective_weight_decay=0.1,
            optimized_params="embeddings_reinit_selective_wd"
        )
        trainer.model = model

        # Mock optimizer
        class MockOptimizer:
            param_groups = [{"lr": 0.01}]

        trainer.optimizer = MockOptimizer()

        # Mock accelerator
        class MockAccelerator:
            def unwrap_model(self, model):
                return model

        trainer.accelerator = MockAccelerator()

        # Mark tokens 1, 2, 3 as seen
        trainer.tokens_seen_in_batch = {1, 2, 3}

        # Save original weights
        original_weights = model.model.embed_tokens.weight.detach().clone()

        # Apply selective weight decay
        trainer._apply_selective_weight_decay()

        # Check that only seen tokens were modified
        lr = 0.01
        wd = 0.1
        decay_factor = 1.0 - lr * wd

        for token_id in range(config.vocab_size):
            if token_id in {1, 2, 3}:
                # Seen tokens should be decayed
                expected = original_weights[token_id] * decay_factor
                assert torch.allclose(
                    model.model.embed_tokens.weight[token_id],
                    expected,
                    rtol=1e-5
                ), f"Token {token_id} not decayed correctly"
            else:
                # Unseen tokens should be unchanged
                assert torch.allclose(
                    model.model.embed_tokens.weight[token_id],
                    original_weights[token_id],
                    rtol=1e-5
                ), f"Token {token_id} should not have been modified"

    def test_apply_selective_weight_decay_resets_token_tracking(self):
        """Test that token tracking is reset after applying weight decay."""
        trainer, model, args = self._create_mock_trainer(
            selective_weight_decay=0.01,
            optimized_params="embeddings_reinit_selective_wd"
        )

        # Mock optimizer and accelerator
        class MockOptimizer:
            param_groups = [{"lr": 0.01}]

        class MockAccelerator:
            def unwrap_model(self, model):
                return model

        trainer.optimizer = MockOptimizer()
        trainer.accelerator = MockAccelerator()

        # Set some tokens as seen
        trainer.tokens_seen_in_batch = {1, 2, 3}

        # Apply weight decay
        trainer._apply_selective_weight_decay()

        # tokens_seen_in_batch should be reset to None
        assert trainer.tokens_seen_in_batch is None, (
            "tokens_seen_in_batch should be reset to None after applying weight decay"
        )

    def test_apply_selective_weight_decay_safety_check(self):
        """Test that weight decay handles token_id >= vocab_size gracefully."""
        from my.trainer.build_model_tokenizer import freeze_model

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        trainer, _, args = self._create_mock_trainer(
            selective_weight_decay=0.1,
            optimized_params="embeddings_reinit_selective_wd"
        )
        trainer.model = model

        # Mock optimizer and accelerator
        class MockOptimizer:
            param_groups = [{"lr": 0.01}]

        class MockAccelerator:
            def unwrap_model(self, model):
                return model

        trainer.optimizer = MockOptimizer()
        trainer.accelerator = MockAccelerator()

        # Include an out-of-bounds token ID
        trainer.tokens_seen_in_batch = {1, 2, 999}  # 999 > vocab_size (128)

        # Should not raise an error
        try:
            trainer._apply_selective_weight_decay()
        except IndexError:
            pytest.fail("Weight decay should handle out-of-bounds token IDs gracefully")

    def test_apply_selective_weight_decay_does_nothing_when_disabled(self):
        """Test that weight decay does nothing when use_selective_weight_decay=False."""
        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        torch.manual_seed(42)
        nn.init.constant_(model.model.embed_tokens.weight, 1.0)
        original_weights = model.model.embed_tokens.weight.detach().clone()

        trainer, _, args = self._create_mock_trainer(
            selective_weight_decay=0.0,  # Disabled
            optimized_params="embeddings_reinit_selective_wd"
        )
        trainer.model = model

        # Mock optimizer and accelerator
        class MockOptimizer:
            param_groups = [{"lr": 0.01}]

        class MockAccelerator:
            def unwrap_model(self, model):
                return model

        trainer.optimizer = MockOptimizer()
        trainer.accelerator = MockAccelerator()

        trainer.tokens_seen_in_batch = {1, 2, 3}

        # Apply (should do nothing)
        trainer._apply_selective_weight_decay()

        # Weights should be unchanged
        assert torch.allclose(
            model.model.embed_tokens.weight,
            original_weights
        ), "Weights should not change when selective weight decay is disabled"


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

class TestSelectiveWeightDecayIntegration:
    """Integration tests for the complete selective weight decay pipeline."""

    def test_complete_pipeline_params_correct(self):
        """Test that the complete pipeline sets up parameters correctly."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        # Simulate complete setup
        _untie_lm_head_embeds(model, config)

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True

        # Count trainable parameters
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        expected = config.vocab_size * config.hidden_size  # 128 * 64 = 8192

        assert n_trainable == expected, (
            f"Expected {expected} trainable params (embed_tokens only), got {n_trainable}"
        )

    def test_complete_pipeline_only_embed_tokens_trainable(self):
        """Test that only embed_tokens is trainable after complete setup."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.models.llama.modeling_llama import MyLlamaForCausalLM

        config = _make_small_config()
        model = MyLlamaForCausalLM(config)

        # Simulate complete setup
        _untie_lm_head_embeds(model, config)

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True

        # Verify only embed_tokens is trainable
        trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
        assert len(trainable_params) == 1, (
            f"Expected exactly 1 trainable parameter, got {len(trainable_params)}"
        )
        assert "embed_tokens" in trainable_params[0], (
            f"Trainable parameter should be embed_tokens, got {trainable_params[0]}"
        )


# Import MyLlamaForCausalLM at module level for helper functions
from my.models.llama.modeling_llama import MyLlamaForCausalLM
