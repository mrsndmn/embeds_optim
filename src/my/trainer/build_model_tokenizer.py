import torch
import torch.nn as nn

from my.trainer.arguments import (
    MyTrainingArguments,
    AVAILABLE_OPTIMIZED_PARAMS,
)
from transformers import AutoTokenizer

from my.models.llama.modeling_llama import (
    LlamaLinearProjectionEmbedding,
    MyLlamaForCausalLM,
)

def freeze_model(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False

def _build_tokenizer(training_args: MyTrainingArguments, model, torch_dtype=torch.bfloat16):

    model_checkpoint = training_args.model_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    tokenizer.padding_side = "right"
    # Only set pad_token to eos_token if pad_token is not already defined
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer

def _untie_lm_head_embeds(model, config):
    model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model._tied_weights_keys = {}
    config.tie_word_embeddings = False


def build_model_tokenizer(training_args: MyTrainingArguments):
    tokenizer = None
    model_checkpoint = training_args.model_checkpoint

    torch_dtype = torch.bfloat16

    # Load model from checkpoint
    model_checkpoint = training_args.model_checkpoint
    print("Load my llama model from", model_checkpoint)
    model_class = None
    if "lama" in model_checkpoint.lower() or "smollm2" in model_checkpoint.lower():
        model_class = MyLlamaForCausalLM
    else:
        raise ValueError("Unknown model family", model_checkpoint)

    print("model_class", model_class)
    model = model_class.from_pretrained(
        model_checkpoint,
        torch_dtype=torch_dtype,
        attn_implementation="flash_attention_2",
    )

    # Partially freeze model params
    optimized_params = training_args.optimized_params
    print("optimized_params", optimized_params)
    assert any(
        param in AVAILABLE_OPTIMIZED_PARAMS for param in optimized_params.split(",")
    ), f"unknown optimized_params value: {optimized_params}. available ones: {AVAILABLE_OPTIMIZED_PARAMS}"

    config = model.config

    if optimized_params == "full":
        pass
    elif optimized_params == "embeddings":
        _untie_lm_head_embeds(model, config)

        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True
    elif optimized_params == "lm_head":
        freeze_model(model)
        for p in model.lm_head.parameters():
            p.requires_grad = True
    elif optimized_params == "embeddings_lm_head":
        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True
    elif optimized_params == "embeddings_linear_projection":
        low_dim = training_args.embedding_low_dim
        proj_init = getattr(training_args, "embedding_linear_proj_init", "default")
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim
        # Replace embed_tokens with composite: high_dim (frozen) + low_dim + linear (trainable)
        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        # Apply custom initialisation to the linear projection layer
        if proj_init == "zeros":
            nn.init.zeros_(composite.linear.weight)
            if composite.linear.bias is not None:
                nn.init.zeros_(composite.linear.bias)
            print(f"[build_model] linear projection init: zeros")
        elif proj_init == "normal_1e-5":
            nn.init.normal_(composite.linear.weight, mean=0.0, std=1e-5)
            if composite.linear.bias is not None:
                nn.init.zeros_(composite.linear.bias)
            print(f"[build_model] linear projection init: normal(mean=0, std=1e-5)")
        else:  # "default" — keep PyTorch kaiming-uniform
            print(f"[build_model] linear projection init: default (kaiming-uniform)")

        model.model.embed_tokens = composite
        # Do not tie lm_head to embed when using linear projection.
        _untie_lm_head_embeds(model, config)

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

    elif optimized_params == "embeddings_reinit":
        # Reinitialise embed_tokens with normal(mean=0, std=1/sqrt(hidden_size)), then train it.
        _untie_lm_head_embeds(model, config)

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)
        print(f"[build_model] embeddings_reinit: reinitialised embed_tokens with normal(0, {std:.6f})")

        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True

    elif optimized_params == "embeddings_linear_projection_reinit":
        # Same as embeddings_linear_projection but BOTH embedding tables are randomly reinitialised.
        # low_dim_embed and high_dim_embed: normal(mean=0, std=1/sqrt(hidden_size)).
        # linear: default kaiming-uniform init (PyTorch default — no override).
        low_dim = training_args.embedding_low_dim
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        # Untie lm_head BEFORE reinitialising high_dim_embed, because high_dim_embed
        # still shares the same weight tensor as lm_head at this point (tied weights).
        # Cloning first ensures lm_head keeps its pretrained weights while
        # high_dim_embed is overwritten with random normal values.
        model.model.embed_tokens = composite
        _untie_lm_head_embeds(model, config)

        # Reinitialise both embedding tables with normal(mean=0, std=1/sqrt(hidden_size))
        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)
        print(f"[build_model] embeddings_linear_projection_reinit: reinitialised high_dim_embed and low_dim_embed with normal(0, {std:.6f})")
        print(f"[build_model] embeddings_linear_projection_reinit: linear projection uses default kaiming-uniform init")

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

    elif optimized_params == "embeddings_linear_projection_reinit_muon":
        # Same as embeddings_linear_projection_reinit but with split optimizer:
        # Muon for linear layer, AdamW for embeddings.
        # low_dim_embed and high_dim_embed: normal(mean=0, std=1/sqrt(hidden_size)).
        # linear: default kaiming-uniform init (PyTorch default — no override).
        low_dim = training_args.embedding_low_dim
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        # Untie lm_head BEFORE reinitialising high_dim_embed, because high_dim_embed
        # still shares the same weight tensor as lm_head at this point (tied weights).
        # Cloning first ensures lm_head keeps its pretrained weights while
        # high_dim_embed is overwritten with random normal values.
        model.model.embed_tokens = composite
        _untie_lm_head_embeds(model, config)

        # Reinitialise both embedding tables with normal(mean=0, std=1/sqrt(hidden_size))
        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(composite.high_dim_embed.weight, mean=0.0, std=std)
        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=std)
        print(f"[build_model] embeddings_linear_projection_reinit_muon: reinitialised high_dim_embed and low_dim_embed with normal(0, {std:.6f})")
        print(f"[build_model] embeddings_linear_projection_reinit_muon: linear projection uses default kaiming-uniform init")
        print(f"[build_model] embeddings_linear_projection_reinit_muon: will use split optimizer (Muon for linear, AdamW for embeddings)")

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

        # Mark that this model needs split optimizer (will be handled in trainer)
        model._use_split_optimizer = True
        model._split_optimizer_config = {
            'linear_params': list(composite.linear.parameters()),
            'embedding_params': list(composite.low_dim_embed.parameters()),  # Only trainable embeddings
        }

    elif optimized_params == "embeddings_linear_projection_pretrained":
        # Pretrained high_dim_embed (frozen) + full-scale low_dim_embed + zero-init linear.
        # low_dim_embed: normal(mean=0, std=initializer_range) — full scale.
        # linear: zeros — LP correction is zero at init, avoids Adam second-moment mismatch.
        # high_dim_embed: keep pretrained weights (frozen).
        low_dim = training_args.embedding_low_dim
        lp_embed_std = config.initializer_range
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        model.model.embed_tokens = composite
        # Do not tie lm_head to embed when using linear projection.
        _untie_lm_head_embeds(model, config)

        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=lp_embed_std)
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        print(f"[build_model] embeddings_linear_projection_pretrained: high_dim_embed keeps pretrained weights (frozen)")
        print(f"[build_model] embeddings_linear_projection_pretrained: low_dim_embed init normal(0, {lp_embed_std}), linear init zeros")

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True

    elif optimized_params == "embeddings_linear_projection_pretrained_lm_head":
        # Same as embeddings_linear_projection_pretrained but ALSO unfreezes lm_head.
        # This allows training both the projection path and the output layer simultaneously
        # while keeping the pretrained high_dim embeddings and backbone frozen.
        # Useful for vocabulary extension scenarios (e.g., Russian vocab adaptation).
        # low_dim_embed: normal(mean=0, std=initializer_range) — full scale.
        # linear: zeros — LP correction is zero at init, avoids Adam second-moment mismatch.
        # high_dim_embed: keep pretrained weights (frozen).
        # lm_head: keep pretrained weights (trainable).
        low_dim = training_args.embedding_low_dim
        lp_embed_std = config.initializer_range
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        model.model.embed_tokens = composite
        # Do not tie lm_head to embed when using linear projection.
        _untie_lm_head_embeds(model, config)

        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=lp_embed_std)
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        print(f"[build_model] embeddings_linear_projection_pretrained_lm_head: high_dim_embed keeps pretrained weights (frozen)")
        print(f"[build_model] embeddings_linear_projection_pretrained_lm_head: low_dim_embed init normal(0, {lp_embed_std}), linear init zeros")
        print(f"[build_model] embeddings_linear_projection_pretrained_lm_head: lm_head keeps pretrained weights (trainable)")

        freeze_model(model)
        for p in composite.low_dim_embed.parameters():
            p.requires_grad = True
        for p in composite.linear.parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True

    elif optimized_params == "embeddings_reinit_selective_wd":
        # Reinitialise embed_tokens with normal(mean=0, std=1/sqrt(hidden_size)), then train it.
        # Selective weight decay (decoupled AdamW-style) will be applied by the Trainer
        # only to embeddings of tokens that appear in the current batch.
        _untie_lm_head_embeds(model, config)

        hidden_size = config.hidden_size
        std = hidden_size ** -0.5
        nn.init.normal_(model.model.embed_tokens.weight, mean=0.0, std=std)
        print(f"[build_model] embeddings_reinit_selective_wd: reinitialised embed_tokens with normal(0, {std:.6f})")
        print(f"[build_model] embeddings_reinit_selective_wd: selective weight decay will be applied by Trainer (strength={training_args.selective_weight_decay})")

        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True

    elif optimized_params == "full_unfreeze_with_linear_projection":
        # Full model unfreeze + linear projection embeddings.
        # All model parameters are trainable, including the backbone.
        # Embeddings use the projection architecture: linear(low_dim_embed(ids)) + high_dim_embed(ids).
        # Useful for full adaptation with the linear projection trick (e.g., Russian vocab adaptation).
        # low_dim_embed: normal(mean=0, std=initializer_range) — full scale, matches new token init in high_dim_embed.
        # linear: zeros — LP correction is zero at init, so pretrained high_dim_embed is undisturbed.
        # high_dim_embed: keep pretrained weights (trainable).
        # All other layers: keep pretrained weights (trainable).
        #
        # Init rationale: initialising both low_dim_embed and linear near-zero (std=1e-5) creates an
        # Adam second-moment mismatch. linear.weight gradient is proportional to low_dim_embed output,
        # so while low_dim_embed is near-zero, linear accumulates a tiny second moment. Once low_dim_embed
        # grows, linear suddenly gets large gradients against a near-zero second moment → oversized Adam
        # steps → loss spike. Fix: linear=zeros keeps LP correction=0 at init; low_dim_embed at full
        # scale ensures linear's second moment builds correctly from step 1.
        low_dim = training_args.embedding_low_dim
        lp_embed_std = config.initializer_range  # matches scale of new Russian token rows in high_dim_embed
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        model.model.embed_tokens = composite
        # Do not tie lm_head to embed when using linear projection.
        _untie_lm_head_embeds(model, config)

        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=lp_embed_std)
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        print(f"[build_model] full_unfreeze_with_linear_projection: high_dim_embed keeps pretrained weights (trainable)")
        print(f"[build_model] full_unfreeze_with_linear_projection: low_dim_embed init normal(0, {lp_embed_std}), linear init zeros")
        print(f"[build_model] full_unfreeze_with_linear_projection: all model parameters are trainable (full unfreeze)")

        # All parameters are already trainable by default, so no freezing/unfreezing needed

    elif optimized_params == "lora_with_linear_projection":
        # LoRA (r=256, rsLoRA) + linear projection embeddings.
        # Backbone: LoRA adapters with r=256, rsLoRA scaling.
        # Embeddings: all composite params trainable (high_dim_embed, low_dim_embed, linear).
        # lm_head: trainable (saved as module).
        # Useful for efficient adaptation with linear projection trick.
        # See full_unfreeze_with_linear_projection for init rationale.
        from peft import LoraConfig, TaskType

        low_dim = training_args.embedding_low_dim
        lp_embed_std = config.initializer_range  # matches scale of new Russian token rows in high_dim_embed
        use_bias = getattr(training_args, "embedding_linear_projection_bias", True)

        config.use_embedding_linear_projection = True
        config.embedding_low_dim = low_dim

        old_embed = model.model.embed_tokens
        composite = LlamaLinearProjectionEmbedding(
            high_dim_embed=old_embed,
            vocab_size=config.vocab_size,
            embedding_low_dim=low_dim,
            hidden_size=config.hidden_size,
            padding_idx=config.pad_token_id,
            bias=use_bias,
        )

        model.model.embed_tokens = composite
        # Do not tie lm_head to embed when using linear projection.
        _untie_lm_head_embeds(model, config)

        nn.init.normal_(composite.low_dim_embed.weight, mean=0.0, std=lp_embed_std)
        nn.init.zeros_(composite.linear.weight)
        if composite.linear.bias is not None:
            nn.init.zeros_(composite.linear.bias)
        print(f"[build_model] lora_with_linear_projection: high_dim_embed keeps pretrained weights (trainable)")
        print(f"[build_model] lora_with_linear_projection: low_dim_embed init normal(0, {lp_embed_std}), linear init zeros")
        print(f"[build_model] lora_with_linear_projection: LoRA r=256, use_rslora=True")

        # Apply LoRA to the backbone
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=256,  # rank
            lora_alpha=256,  # scaling factor (will be adjusted by rsLoRA)
            lora_dropout=0.0,
            use_rslora=True,  # use rsLoRA scaling (alpha / sqrt(r))
            # Exclude embeddings from LoRA (we handle them separately with linear projection)
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model.add_adapter(lora_config, adapter_name="lora_1")

        for p in composite.parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True

    elif optimized_params == "lora":
        from peft import LoraConfig, TaskType

        # create LoRA configuration object
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,  # type of task to train on
            inference_mode=False,  # set to False for training
            exclude_modules=["lm_head", "model.embed_tokens"],
            modules_to_save=["lm_head", "model.embed_tokens"],
            r=32,  # dimension of the smaller matrices
            lora_alpha=64,  # scaling factor
            lora_dropout=0.1,  # dropout of LoRA layers
        )
        model.add_adapter(lora_config, adapter_name="lora_1")
    else:
        raise ValueError(f"Unknown optimized_params: {optimized_params}")

    print("model", type(model))
    print("model", model)
    print("num trainable model parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("num freezed model parameters:", sum(p.numel() for p in model.parameters() if not p.requires_grad))

    tokenizer = _build_tokenizer(training_args, model, torch_dtype=torch_dtype)

    return model, tokenizer
