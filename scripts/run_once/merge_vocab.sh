PYTHONPATH=./src python scripts/run_once/merge_vocab.py \
  --input_model unsloth/Llama-3.2-1B \
  --ru_vocab_model ai-sage/GigaChat-20B-A3B-instruct-bf16 \
  --output_dir artifacts/experiments/original_models/Llama-3.2-ru-giga-1B/checkpoint-0/

PYTHONPATH=./src python scripts/run_once/merge_vocab.py \
  --input_model unsloth/Llama-3.2-1B \
  --ru_vocab_model t-tech/T-pro-it-2.0 \
  --output_dir artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B/checkpoint-0/