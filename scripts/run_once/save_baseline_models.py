import os
import transformers
from transformers import AutoModelForCausalLM
import torch

from my.constants import BASELINE_MODELS

if __name__ == '__main__':

    model_names = BASELINE_MODELS

    for model_name in model_names:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)

        model_name_slug = model_name.split('/')[-1]

        save_dir = f'artifacts/experiments/original_models/{model_name_slug}/checkpoint-0'
        if os.path.isdir(save_dir):
            print("already exists")
            continue

        model.save_pretrained(save_dir)
        print("saved to", save_dir)

