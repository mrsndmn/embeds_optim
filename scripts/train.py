import os
import random
import shutil
from pathlib import Path

import datasets
import torch
import torch.profiler
import transformers
from accelerate import PartialState
from datasets import load_dataset


from transformers import TrainerCallback

from my.data.dataset import build_my_dataset
from my.data.dataloader import build_my_dataloader
from my.trainer.job_progress_callback import JobProgressCallback
from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS, MyTrainingArguments
from my.trainer.build_model_tokenizer import build_model_tokenizer
from my.trainer.trainer import MyTrainer
from my.trainer.loss import ForCausalLMLossFusedLinearCE


if __name__ == "__main__":

    import subprocess

    subprocess.check_output(["nvidia-smi"])

    hf_parser = transformers.HfArgumentParser(MyTrainingArguments)
    (training_args,) = hf_parser.parse_args_into_dataclasses()

    assert training_args.output_dir != "", "output_dir is required"
    assert training_args.model_checkpoint != "", "model_checkpoint is required"
    assert "/experiments_in_progress/" in training_args.output_dir, "experiments_in_progress must be in output_dir"
    assert training_args.optimized_params in AVAILABLE_OPTIMIZED_PARAMS, "optimized_params must be in AVAILABLE_OPTIMIZED_PARAMS"

    compute_metrics = None
    data_collator = None

    model, tokenizer = build_model_tokenizer(training_args)

    state = PartialState()
    with state.local_main_process_first():
        train_dataset = build_my_dataset(training_args)

    data_collator = build_my_dataloader(training_args, tokenizer)

    trackers_project_name = os.path.basename(training_args.output_dir)
    training_args.run_name = trackers_project_name

    callbacks = []
    master_host_prefix = os.environ.get("MASTER_HOST_PREFIX")
    if master_host_prefix:
        output_file = Path("/workspace-SR004.nfs2/arkhip/run-jobs") / f"{master_host_prefix}.json"
        print(f"Adding JobProgressCallback for master host prefix: {master_host_prefix} to {output_file}")
        callbacks.append(JobProgressCallback(output_file=output_file))
    transformers.logging.set_verbosity_info()

    trainer_kwargs = {
        "callbacks": callbacks,
        "processing_class": tokenizer,
        "args": training_args,
        "train_dataset": train_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "compute_loss_func": ForCausalLMLossFusedLinearCE,
    }

    trainer = MyTrainer(
        model,
        **trainer_kwargs,
    )

    trainer.accelerator.init_trackers(
        project_name=trackers_project_name,
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    out_dir_path = Path(training_args.output_dir)

    if state.is_main_process:
        print("Main process. Moving experiment directory to finished_target_dir")

        finished_target_dir = Path(str(out_dir_path).replace("/experiments_in_progress/", "/experiments/"))
        print("finished_target_dir", finished_target_dir)
        while True:
            if finished_target_dir.exists():
                # Add random suffix to avoid overwriting
                finished_target_dir = finished_target_dir.parent / f"{finished_target_dir.name}_duplicate_{random.randint(1, 1000000)}"
                continue
            break

        os.makedirs(finished_target_dir.parent, exist_ok=True)

        shutil.move(out_dir_path, finished_target_dir.parent)
        print("Moved from", out_dir_path, "to finished_target_dir", finished_target_dir)
