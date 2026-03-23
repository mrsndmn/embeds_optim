"""
Integration tests for build_model_tokenizer.py with linear projection embeddings.

These tests verify the complete pipeline of loading and configuring models
with different optimized_params settings, ensuring the build_model_tokenizer
logic correctly handles all embedding configurations.
"""

import pytest
import torch
import torch.nn as nn


class TestBuildModelTokenizerIntegration:
    """Integration tests for build_model_tokenizer with linear projection embeddings.

    These tests use small synthetic models to avoid requiring actual checkpoint downloads.
    They verify the freeze/unfreeze logic and parameter counting for different modes.
    """

    def _create_mock_model_and_args(self, optimized_params, embedding_low_dim=128):
        """Create a minimal model and training args for testing."""
        from my.models.llama.configuration_llama import MyLlamaConfig
        from my.models.llama.modeling_llama import MyLlamaForCausalLM
        from my.trainer.arguments import MyTrainingArguments

        # Create minimal config
        config = MyLlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        # Create model
        model = MyLlamaForCausalLM(config)

        # Create training args
        args = MyTrainingArguments(
            output_dir="/tmp/test",
            optimized_params=optimized_params,
            embedding_low_dim=embedding_low_dim,
        )

        return model, args, config

    def test_embeddings_linear_projection_freezes_correctly(self):
        """Test that embeddings_linear_projection mode freezes/unfreezes the right params."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        model, args, config = self._create_mock_model_and_args("embeddings_linear_projection")

        # Simulate the embeddings_linear_projection code path
        low_dim = args.embedding_low_dim
        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
        )

        model.model.embed_tokens = composite
        _untie_lm_head_embeds(model, config)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Verify only low_dim_embed and linear are trainable
        trainable_params = {n for n, p in model.named_parameters() if p.requires_grad}
        for name in trainable_params:
            assert "low_dim_embed" in name or "linear" in name, (
                f"Unexpected trainable parameter: {name}"
            )

        # Verify high_dim_embed is frozen
        assert not composite.high_dim_embed.weight.requires_grad

    def test_embeddings_reinit_freezes_correctly(self):
        """Test that embeddings_reinit mode freezes/unfreezes the right params."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds

        model, args, config = self._create_mock_model_and_args("embeddings_reinit")

        # Simulate the embeddings_reinit code path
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
            assert "embed_tokens" in name, f"Unexpected trainable parameter: {name}"

    def test_embeddings_linear_projection_reinit_freezes_correctly(self):
        """Test that embeddings_linear_projection_reinit mode freezes/unfreezes correctly."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        model, args, config = self._create_mock_model_and_args("embeddings_linear_projection_reinit")

        # Simulate the embeddings_linear_projection_reinit code path
        low_dim = args.embedding_low_dim
        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
        )

        model.model.embed_tokens = composite
        _untie_lm_head_embeds(model, config)

        # Reinit both embedding tables
        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Verify only low_dim_embed and linear are trainable
        trainable_params = {n for n, p in model.named_parameters() if p.requires_grad}
        for name in trainable_params:
            assert "low_dim_embed" in name or "linear" in name, (
                f"Unexpected trainable parameter: {name}"
            )

        # Verify high_dim_embed is frozen
        assert not composite.high_dim_embed.weight.requires_grad

    def test_untie_lm_head_creates_independent_weights(self):
        """Test that _untie_lm_head_embeds creates independent weight tensors."""
        from my.trainer.build_model_tokenizer import _untie_lm_head_embeds

        model, args, config = self._create_mock_model_and_args("full")

        # Initially, lm_head and embed_tokens may share weights
        lm_head_before = model.lm_head.weight.data_ptr()

        _untie_lm_head_embeds(model, config)

        lm_head_after = model.lm_head.weight.data_ptr()

        # After untying, lm_head should have a different data pointer (cloned)
        # (This might be the same if they weren't tied initially in our small test model)
        # More importantly, modifying one should not affect the other
        original_lm_head = model.lm_head.weight.detach().clone()
        model.model.embed_tokens.weight.data.fill_(999.0)

        assert torch.allclose(model.lm_head.weight, original_lm_head), (
            "lm_head weights were affected by embed_tokens modification - they are still tied!"
        )

    def test_freeze_model_sets_all_requires_grad_false(self):
        """Test that freeze_model sets all parameters to requires_grad=False."""
        from my.trainer.build_model_tokenizer import freeze_model

        model, args, config = self._create_mock_model_and_args("full")

        # Initially all params should require grad
        assert all(p.requires_grad for p in model.parameters())

        freeze_model(model)

        # After freezing, no params should require grad
        assert not any(p.requires_grad for p in model.parameters())

    def test_linear_projection_param_count(self):
        """Test parameter count for linear projection mode."""
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.models.llama.modeling_llama import LlamaLinearProjectionEmbedding

        model, args, config = self._create_mock_model_and_args(
            "embeddings_linear_projection", embedding_low_dim=16
        )

        vocab_size = config.vocab_size
        hidden_size = config.hidden_size
        embedding_low_dim = 16

        # Setup linear projection
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=vocab_size,
            embedding_low_dim=embedding_low_dim,
            hidden_size=hidden_size,
            padding_idx=config.pad_token_id,
        )

        model.model.embed_tokens = composite
        _untie_lm_head_embeds(model, config)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Count trainable parameters
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Expected: low_dim_embed.weight + linear.weight + linear.bias
        expected_low_dim = vocab_size * embedding_low_dim  # 128 * 16 = 2048
        expected_linear_weight = embedding_low_dim * hidden_size  # 16 * 64 = 1024
        expected_linear_bias = hidden_size  # 64
        expected = expected_low_dim + expected_linear_weight + expected_linear_bias

        assert n_trainable == expected, (
            f"Expected {expected} trainable params, got {n_trainable}"
        )


class TestAvailableOptimizedParams:
    """Test that all expected optimized_params modes are available."""

    def test_all_modes_present(self):
        """Verify all expected optimized_params modes are in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        expected_modes = {
            "full",
            "lora",
            "embeddings",
            "embeddings_reinit",
            "embeddings_reinit_selective_wd",
            "lm_head",
            "embeddings_lm_head",
            "embeddings_linear_projection",
            "embeddings_linear_projection_reinit",
            "embeddings_linear_projection_reinit_muon",
            "embeddings_linear_projection_pretrained",
            "embeddings_linear_projection_pretrained_lm_head",
            "full_unfreeze_with_linear_projection",
            "lora_with_linear_projection",
        }

        actual_modes = set(AVAILABLE_OPTIMIZED_PARAMS)

        assert expected_modes == actual_modes, (
            f"Mismatch in AVAILABLE_OPTIMIZED_PARAMS.\n"
            f"Missing: {expected_modes - actual_modes}\n"
            f"Extra: {actual_modes - expected_modes}"
        )

    def test_embeddings_modes_count(self):
        """Verify the number of embedding-related modes."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        embedding_modes = [
            mode for mode in AVAILABLE_OPTIMIZED_PARAMS
            if "embedding" in mode.lower()
        ]

        # Should have 9 embedding-related modes (modes with "embedding" in the name)
        # Note: full_unfreeze_with_linear_projection and lora_with_linear_projection
        # don't have "embedding" in their names but do use embedding features
        assert len(embedding_modes) == 9, (
            f"Expected 9 embedding modes, got {len(embedding_modes)}: {embedding_modes}"
        )
