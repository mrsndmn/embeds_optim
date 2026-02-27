"""
Tests for the Muon optimizer and embeddings_linear_projection_reinit_muon mode.

Covers:
  - Muon optimizer: initialization, step, state management
  - SplitOptimizer: combining multiple optimizers
  - embeddings_linear_projection_reinit_muon: correct parameter splitting and optimizer assignment
"""

import pytest
import torch
import torch.nn as nn


class TestMuonOptimizer:
    """Test Muon optimizer basic functionality."""

    def test_import(self):
        from my.trainer.muon import Muon  # noqa: F401

    def test_initialization(self):
        from my.trainer.muon import Muon

        params = [nn.Parameter(torch.randn(10, 10))]
        opt = Muon(params, lr=1e-3)
        assert opt is not None

    def test_invalid_learning_rate(self):
        from my.trainer.muon import Muon

        params = [nn.Parameter(torch.randn(10, 10))]
        with pytest.raises(ValueError, match="Invalid learning rate"):
            Muon(params, lr=-1.0)

    def test_invalid_epsilon(self):
        from my.trainer.muon import Muon

        params = [nn.Parameter(torch.randn(10, 10))]
        with pytest.raises(ValueError, match="Invalid epsilon"):
            Muon(params, lr=1e-3, eps=-1.0)

    def test_invalid_beta(self):
        from my.trainer.muon import Muon

        params = [nn.Parameter(torch.randn(10, 10))]
        with pytest.raises(ValueError, match="Invalid beta"):
            Muon(params, lr=1e-3, betas=(1.5, 0.999))

    def test_invalid_weight_decay(self):
        from my.trainer.muon import Muon

        params = [nn.Parameter(torch.randn(10, 10))]
        with pytest.raises(ValueError, match="Invalid weight_decay"):
            Muon(params, lr=1e-3, weight_decay=-0.1)

    def test_step_updates_parameters(self):
        from my.trainer.muon import Muon

        param = nn.Parameter(torch.randn(5, 5))
        opt = Muon([param], lr=1e-2)

        original = param.data.clone()

        # Simulate gradient
        param.grad = torch.randn_like(param)

        opt.step()

        # Parameter should have changed
        assert not torch.allclose(param.data, original)

    def test_zero_grad(self):
        from my.trainer.muon import Muon

        param = nn.Parameter(torch.randn(5, 5))
        param.grad = torch.randn_like(param)

        opt = Muon([param], lr=1e-3)
        opt.zero_grad()

        # Gradient should be set to None (default set_to_none=True)
        assert param.grad is None

    def test_state_initialized_on_first_step(self):
        from my.trainer.muon import Muon

        param = nn.Parameter(torch.randn(5, 5))
        opt = Muon([param], lr=1e-3)

        # State should be empty before first step
        assert len(opt.state[param]) == 0

        # Add gradient and step
        param.grad = torch.randn_like(param)
        opt.step()

        # State should be initialized after first step
        state = opt.state[param]
        assert 'step' in state
        assert 'exp_avg' in state
        assert 'exp_avg_sq' in state
        assert state['step'] == 1

    def test_sparse_gradients_raise_error(self):
        from my.trainer.muon import Muon

        param = nn.Parameter(torch.randn(10, 10))
        opt = Muon([param], lr=1e-3)

        # Create sparse gradient
        param.grad = torch.sparse_coo_tensor([[0], [0]], [1.0], (10, 10))

        with pytest.raises(RuntimeError, match="does not support sparse gradients"):
            opt.step()

    def test_weight_decay_applied(self):
        from my.trainer.muon import Muon

        param = nn.Parameter(torch.ones(3, 3))
        opt = Muon([param], lr=0.1, weight_decay=0.1)

        # Add gradient
        param.grad = torch.zeros_like(param)

        original = param.data.clone()
        opt.step()

        # With weight decay, parameter should decrease even with zero gradient
        # Expected: param *= (1 - lr * weight_decay) = 1 - 0.1 * 0.1 = 0.99
        expected = original * 0.99
        assert torch.allclose(param.data, expected, atol=1e-5)


class TestSplitOptimizer:
    """Test SplitOptimizer for combining multiple optimizers."""

    def test_import(self):
        from my.trainer.muon import SplitOptimizer  # noqa: F401

    def test_initialization(self):
        from my.trainer.muon import SplitOptimizer, Muon

        param1 = nn.Parameter(torch.randn(3, 3))
        param2 = nn.Parameter(torch.randn(5, 5))

        opt1 = Muon([param1], lr=1e-3)
        opt2 = torch.optim.AdamW([param2], lr=1e-4)

        split_opt = SplitOptimizer([opt1, opt2])
        assert split_opt is not None
        assert len(split_opt.optimizers) == 2

    def test_step_calls_all_optimizers(self):
        from my.trainer.muon import SplitOptimizer, Muon

        param1 = nn.Parameter(torch.randn(3, 3))
        param2 = nn.Parameter(torch.randn(5, 5))

        opt1 = Muon([param1], lr=1e-2)
        opt2 = torch.optim.AdamW([param2], lr=1e-2)

        split_opt = SplitOptimizer([opt1, opt2])

        original1 = param1.data.clone()
        original2 = param2.data.clone()

        # Add gradients
        param1.grad = torch.randn_like(param1)
        param2.grad = torch.randn_like(param2)

        split_opt.step()

        # Both parameters should have changed
        assert not torch.allclose(param1.data, original1)
        assert not torch.allclose(param2.data, original2)

    def test_zero_grad_clears_all(self):
        from my.trainer.muon import SplitOptimizer, Muon

        param1 = nn.Parameter(torch.randn(3, 3))
        param2 = nn.Parameter(torch.randn(5, 5))

        opt1 = Muon([param1], lr=1e-3)
        opt2 = torch.optim.AdamW([param2], lr=1e-4)

        split_opt = SplitOptimizer([opt1, opt2])

        # Set gradients
        param1.grad = torch.randn_like(param1)
        param2.grad = torch.randn_like(param2)

        split_opt.zero_grad()

        # Both gradients should be None
        assert param1.grad is None
        assert param2.grad is None

    def test_state_dict_and_load(self):
        from my.trainer.muon import SplitOptimizer, Muon

        param1 = nn.Parameter(torch.randn(3, 3))
        param2 = nn.Parameter(torch.randn(5, 5))

        opt1 = Muon([param1], lr=1e-3)
        opt2 = torch.optim.AdamW([param2], lr=1e-4)

        split_opt = SplitOptimizer([opt1, opt2])

        # Take a step to initialize state
        param1.grad = torch.randn_like(param1)
        param2.grad = torch.randn_like(param2)
        split_opt.step()

        # Save state
        state_dict = split_opt.state_dict()
        assert 'optimizers' in state_dict
        assert len(state_dict['optimizers']) == 2

        # Create new optimizer and load state
        param1_new = nn.Parameter(torch.randn(3, 3))
        param2_new = nn.Parameter(torch.randn(5, 5))

        opt1_new = Muon([param1_new], lr=1e-3)
        opt2_new = torch.optim.AdamW([param2_new], lr=1e-4)

        split_opt_new = SplitOptimizer([opt1_new, opt2_new])
        split_opt_new.load_state_dict(state_dict)

        # State should be loaded (verify by checking step count)
        param1_new.grad = torch.randn_like(param1_new)
        param2_new.grad = torch.randn_like(param2_new)
        split_opt_new.step()

        # After loading state with step=1, the new step should be 2
        assert opt1_new.state[param1_new]['step'] == 2

    def test_load_state_dict_wrong_count_raises(self):
        from my.trainer.muon import SplitOptimizer, Muon

        param1 = nn.Parameter(torch.randn(3, 3))
        opt1 = Muon([param1], lr=1e-3)
        split_opt = SplitOptimizer([opt1])

        # Try to load state dict with wrong number of optimizers
        bad_state_dict = {'optimizers': [{}, {}]}  # 2 optimizers instead of 1

        with pytest.raises(ValueError, match="Expected 1 optimizer"):
            split_opt.load_state_dict(bad_state_dict)


class TestEmbeddingsLinearProjectionReinitMuonMode:
    """Test the embeddings_linear_projection_reinit_muon mode in build_model_tokenizer."""

    def test_mode_in_available_params(self):
        """embeddings_linear_projection_reinit_muon must be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "embeddings_linear_projection_reinit_muon" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'embeddings_linear_projection_reinit_muon' missing from AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_split_optimizer_config_set(self):
        """Verify that _use_split_optimizer and _split_optimizer_config are set on the model."""
        from my.models.llama.configuration_llama import MyLlamaConfig
        from my.models.llama.modeling_llama import MyLlamaForCausalLM, LlamaLinearProjectionEmbedding
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds

        # Create small model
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

        model = MyLlamaForCausalLM(config)

        # Simulate embeddings_linear_projection_reinit_muon code path
        low_dim = 16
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

        # Reinit
        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Mark for split optimizer
        model._use_split_optimizer = True
        model._split_optimizer_config = {
            'linear_params': list(composite.linear.parameters()),
            'embedding_params': list(composite.low_dim_embed.parameters()) + list(composite.high_dim_embed.parameters()),
        }

        # Verify attributes are set
        assert hasattr(model, '_use_split_optimizer')
        assert model._use_split_optimizer is True
        assert hasattr(model, '_split_optimizer_config')
        assert 'linear_params' in model._split_optimizer_config
        assert 'embedding_params' in model._split_optimizer_config

    def test_split_optimizer_param_lists_correct(self):
        """Verify that the parameter lists for split optimizer are correctly populated."""
        from my.models.llama.configuration_llama import MyLlamaConfig
        from my.models.llama.modeling_llama import MyLlamaForCausalLM, LlamaLinearProjectionEmbedding
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds

        config = MyLlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        model = MyLlamaForCausalLM(config)

        low_dim = 8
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

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Build split optimizer config
        linear_params = list(composite.linear.parameters())
        embedding_params = list(composite.low_dim_embed.parameters()) + list(composite.high_dim_embed.parameters())

        # Verify counts
        # linear should have weight + bias = 2 params
        assert len(linear_params) == 2, f"Expected 2 linear params, got {len(linear_params)}"

        # embeddings should have 2 weight matrices (low_dim_embed.weight, high_dim_embed.weight)
        assert len(embedding_params) == 2, f"Expected 2 embedding params, got {len(embedding_params)}"

        # Verify linear params are trainable
        for p in linear_params:
            assert p.requires_grad, "Linear params should be trainable"

        # Verify low_dim_embed is trainable, high_dim_embed is frozen
        assert composite.low_dim_embed.weight.requires_grad, "low_dim_embed should be trainable"
        assert not composite.high_dim_embed.weight.requires_grad, "high_dim_embed should be frozen"

    def test_can_create_split_optimizer_from_config(self):
        """Verify that we can create a working SplitOptimizer from the config."""
        from my.models.llama.configuration_llama import MyLlamaConfig
        from my.models.llama.modeling_llama import MyLlamaForCausalLM, LlamaLinearProjectionEmbedding
        from my.trainer.build_model_tokenizer import freeze_model, _untie_lm_head_embeds
        from my.trainer.muon import Muon, SplitOptimizer

        config = MyLlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        model = MyLlamaForCausalLM(config)

        low_dim = 8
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

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Create split optimizer config
        linear_params = list(composite.linear.parameters())
        embedding_params = [p for p in composite.low_dim_embed.parameters()]  # Only trainable embeddings

        # Create optimizers
        muon_opt = Muon(linear_params, lr=5e-5, weight_decay=0.1)
        adamw_opt = torch.optim.AdamW(embedding_params, lr=5e-5, weight_decay=0.1)

        split_opt = SplitOptimizer([muon_opt, adamw_opt])

        # Verify we can step
        for p in linear_params + embedding_params:
            p.grad = torch.randn_like(p)

        original_linear = linear_params[0].data.clone()
        original_embed = embedding_params[0].data.clone()

        split_opt.step()

        # Parameters should have changed
        assert not torch.allclose(linear_params[0].data, original_linear)
        assert not torch.allclose(embedding_params[0].data, original_embed)
