import argparse
import os
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from my.constants import BASELINE_MODELS

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true', help='Overwrite existing checkpoints')
    args = parser.parse_args()

    model_names = BASELINE_MODELS

    for model_name in model_names:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model_name_slug = model_name.split('/')[-1]

        save_dir = f'artifacts/experiments/original_models/{model_name_slug}/checkpoint-0'
        if os.path.isdir(save_dir) and not args.force:
            print("already exists")
            continue

        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print("saved to", save_dir)

