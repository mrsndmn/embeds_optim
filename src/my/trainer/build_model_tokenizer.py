import torch
import torch.nn as nn

from my.trainer.arguments import (
    MyTrainingArguments,
    AVAILABLE_OPTIMIZED_PARAMS,
)
from transformers import AutoTokenizer

from my.models.llama.modeling_llama import MyLlamaForCausalLM

def freeze_model(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False

def _build_tokenizer(training_args: MyTrainingArguments, model, torch_dtype=torch.bfloat16):

    model_checkpoint = training_args.model_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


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

    if optimized_params == "full":
        pass
    elif optimized_params == "embeddings":
        freeze_model(model)
        for p in model.model.embed_tokens.parameters():
            p.requires_grad = True
    elif optimized_params == "lm_head":
        freeze_model(model)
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
