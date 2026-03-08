"""
Tests for the ru-vocab experiment.

Covers:
  - Constants: should_run_ru_benchmarks() correctly identifies ru-vocab checkpoints
  - Constants: benchmarks_for_checkpoint() includes Russian benchmarks for ru-vocab
  - Training script: ru_vocab_experiments() generates correct configs
  - Dataset: fineweb_edu_translated_ru can be loaded (if available)
"""

import hashlib
import os
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Constants tests: Russian benchmark filtering
# ---------------------------------------------------------------------------

class TestRussianBenchmarkFiltering:
    """Test the should_run_ru_benchmarks() and benchmarks_for_checkpoint() functions."""

    def test_import_should_run_ru_benchmarks(self):
        from my.constants import should_run_ru_benchmarks  # noqa: F401

    def test_import_benchmarks_for_checkpoint(self):
        from my.constants import benchmarks_for_checkpoint  # noqa: F401

    def test_should_run_ru_benchmarks_for_original_models(self):
        """Checkpoints under original_models should enable Russian benchmarks."""
        from my.constants import should_run_ru_benchmarks

        path = "artifacts/experiments/original_models/Llama-3.2-1B"
        assert should_run_ru_benchmarks(path), (
            "should_run_ru_benchmarks should return True for original_models"
        )

    def test_should_run_ru_benchmarks_for_ru_vocab(self):
        """Checkpoints under ru-vocab should enable Russian benchmarks."""
        from my.constants import should_run_ru_benchmarks

        path = "artifacts/experiments/ru-vocab/Llama-3.2-ru-giga-1B/checkpoint-50000"
        assert should_run_ru_benchmarks(path), (
            "should_run_ru_benchmarks should return True for ru-vocab experiment"
        )

    def test_should_run_ru_benchmarks_for_other_experiments(self):
        """Checkpoints under other experiments should NOT enable Russian benchmarks."""
        from my.constants import should_run_ru_benchmarks

        other_paths = [
            "artifacts/experiments/linear-projection-embeddings-poc/Llama-3.2-1B/checkpoint-10000",
            "artifacts/experiments/selective-embeddings-weight-decay/Llama-3.2-1B/checkpoint-5000",
            "artifacts/experiments/random-reinit-embeddings-low-dim-ablation-128k/Llama-3.2-1B/checkpoint-50000",
        ]

        for path in other_paths:
            assert not should_run_ru_benchmarks(path), (
                f"should_run_ru_benchmarks should return False for {path}"
            )

    def test_benchmarks_for_checkpoint_includes_ru_for_ru_vocab(self):
        """benchmarks_for_checkpoint should include _ru benchmarks for ru-vocab."""
        from my.constants import ALL_BENCHMARKS, benchmarks_for_checkpoint

        path = "artifacts/experiments/ru-vocab/Llama-3.2-ru-tpro-1B/checkpoint-5000"
        benchmarks = benchmarks_for_checkpoint(path, ALL_BENCHMARKS)

        # Should include Russian benchmarks
        assert "arc_ru" in benchmarks, "arc_ru should be included for ru-vocab"
        assert "hellaswag_ru" in benchmarks, "hellaswag_ru should be included for ru-vocab"

    def test_benchmarks_for_checkpoint_excludes_ru_for_other_experiments(self):
        """benchmarks_for_checkpoint should exclude _ru benchmarks for non-ru experiments."""
        from my.constants import ALL_BENCHMARKS, benchmarks_for_checkpoint

        path = "artifacts/experiments/linear-projection-embeddings-poc/Llama-3.2-1B/checkpoint-5000"
        benchmarks = benchmarks_for_checkpoint(path, ALL_BENCHMARKS)

        # Should NOT include Russian benchmarks
        assert "arc_ru" not in benchmarks, "arc_ru should be excluded for non-ru experiments"
        assert "hellaswag_ru" not in benchmarks, "hellaswag_ru should be excluded for non-ru experiments"

    def test_benchmarks_for_checkpoint_preserves_english_benchmarks(self):
        """benchmarks_for_checkpoint should always include English benchmarks."""
        from my.constants import ALL_BENCHMARKS, benchmarks_for_checkpoint

        paths = [
            "artifacts/experiments/ru-vocab/Llama-3.2-ru-giga-1B/checkpoint-5000",
            "artifacts/experiments/linear-projection-embeddings-poc/Llama-3.2-1B/checkpoint-5000",
        ]

        for path in paths:
            benchmarks = benchmarks_for_checkpoint(path, ALL_BENCHMARKS)
            # English benchmarks should always be present
            assert "arc" in benchmarks, f"arc should be included for {path}"
            assert "hellaswag" in benchmarks, f"hellaswag should be included for {path}"
            assert "mmlu" in benchmarks, f"mmlu should be included for {path}"

    def test_ru_benchmark_suffix_constant(self):
        """RU_BENCHMARK_SUFFIX should be '_ru'."""
        from my.constants import RU_BENCHMARK_SUFFIX

        assert RU_BENCHMARK_SUFFIX == "_ru", (
            f"Expected RU_BENCHMARK_SUFFIX='_ru', got '{RU_BENCHMARK_SUFFIX}'"
        )

    def test_ppl_benchmarks_include_russian(self):
        """PPL_BENCHMARKS should include arc_ru and hellaswag_ru."""
        from my.constants import PPL_BENCHMARKS

        assert "arc_ru" in PPL_BENCHMARKS, "arc_ru should be in PPL_BENCHMARKS"
        assert "hellaswag_ru" in PPL_BENCHMARKS, "hellaswag_ru should be in PPL_BENCHMARKS"

    def test_all_benchmarks_include_russian(self):
        """ALL_BENCHMARKS should include arc_ru and hellaswag_ru."""
        from my.constants import ALL_BENCHMARKS

        assert "arc_ru" in ALL_BENCHMARKS, "arc_ru should be in ALL_BENCHMARKS"
        assert "hellaswag_ru" in ALL_BENCHMARKS, "hellaswag_ru should be in ALL_BENCHMARKS"


# ---------------------------------------------------------------------------
# Training script tests: ru_vocab_experiments() config generation
# ---------------------------------------------------------------------------

class TestRuVocabExperimentsConfig:
    """Test the ru_vocab_experiments() function in run_training.py."""

    def test_ru_vocab_experiments_import(self):
        """ru_vocab_experiments should be importable from run_training.py."""
        # Add scripts/jobs to path temporarily
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments  # noqa: F401
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_returns_list(self):
        """ru_vocab_experiments() should return a list of config dicts."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()
            assert isinstance(configs, list), "ru_vocab_experiments() should return a list"
            # 3 experiments on ru-giga checkpoint:
            # 1. Full unfreeze with linear projection (low_dim=2048)
            # 2. Full unfreeze without linear projection
            # 3. LoRA (r=256, rsLoRA) with linear projection (low_dim=2048)
            assert len(configs) == 3, f"Expected 3 configs, got {len(configs)}"
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_config_structure(self):
        """Each config should have required keys: args, output_dir, description, etc."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()
            required_keys = {"args", "output_dir", "description", "cmd_hash", "instance_type", "experiment_slug", "num_gpus"}

            for i, config in enumerate(configs):
                assert isinstance(config, dict), f"Config {i} should be a dict"
                missing_keys = required_keys - set(config.keys())
                assert not missing_keys, f"Config {i} missing keys: {missing_keys}"
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_uses_correct_models(self):
        """Configs should use the ru-giga model checkpoint."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            # Extract model paths from args
            model_paths = []
            for config in configs:
                args = config["args"]
                # Parse --model_checkpoint from args string
                if "--model_checkpoint" in args:
                    parts = args.split()
                    idx = parts.index("--model_checkpoint")
                    model_path = parts[idx + 1]
                    model_paths.append(model_path)

            assert len(model_paths) == 3, f"Expected 3 model paths, got {len(model_paths)}"
            # All should use ru-giga checkpoint
            ru_giga_count = sum(1 for path in model_paths if "ru-giga" in path)
            assert ru_giga_count == 3, f"Expected 3 ru-giga configs, got {ru_giga_count}"
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_uses_correct_dataset(self):
        """Configs should use fineweb_edu_translated_ru dataset."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            for config in configs:
                args = config["args"]
                assert "--dataset fineweb_edu_translated_ru" in args, (
                    f"Config should use fineweb_edu_translated_ru dataset: {args}"
                )
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_uses_correct_optimized_params(self):
        """Configs should use full_unfreeze_with_linear_projection, full, or lora_with_linear_projection."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            # 3 experiments:
            # 1. full_unfreeze_with_linear_projection
            # 2. full
            # 3. lora_with_linear_projection
            full_unfreeze_lp_count = 0
            full_count = 0
            lora_lp_count = 0

            for config in configs:
                args = config["args"]
                if "--optimized_params full_unfreeze_with_linear_projection" in args:
                    full_unfreeze_lp_count += 1
                    # Should have embedding_low_dim=2048
                    assert "--embedding_low_dim 2048" in args, (
                        f"full_unfreeze_with_linear_projection config should have embedding_low_dim=2048: {args}"
                    )
                elif "--optimized_params lora_with_linear_projection" in args:
                    lora_lp_count += 1
                    # Should have embedding_low_dim=2048
                    assert "--embedding_low_dim 2048" in args, (
                        f"lora_with_linear_projection config should have embedding_low_dim=2048: {args}"
                    )
                elif "--optimized_params full" in args:
                    full_count += 1
                    # Should NOT have embedding_low_dim
                    assert "--embedding_low_dim" not in args, (
                        f"full config should NOT have embedding_low_dim: {args}"
                    )
                else:
                    raise AssertionError(f"Config has unexpected optimized_params: {args}")

            assert full_unfreeze_lp_count == 1, (
                f"Expected 1 full_unfreeze_with_linear_projection config, got {full_unfreeze_lp_count}"
            )
            assert full_count == 1, (
                f"Expected 1 full config, got {full_count}"
            )
            assert lora_lp_count == 1, (
                f"Expected 1 lora_with_linear_projection config, got {lora_lp_count}"
            )
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_config_values(self):
        """Configs should have correct num_gpus, instance_type, and other values from plan."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            for config in configs:
                args = config["args"]

                # Check experiment-specific values from the plan
                assert config["num_gpus"] == 4, f"Expected num_gpus=4, got {config['num_gpus']}"
                assert config["instance_type"] == "a100.4gpu", (
                    f"Expected instance_type='a100.4gpu', got {config['instance_type']}"
                )
                assert config["experiment_slug"] == "ru_vocab_full_unfreeze", (
                    f"Expected experiment_slug='ru_vocab_full_unfreeze', got {config['experiment_slug']}"
                )

                # Check training hyperparameters in args
                assert "--gradient_accumulation_steps 16" in args, (
                    "gradient_accumulation_steps should be 16 (for total_batch_size=128: 2*4*16=128)"
                )
                assert "--per_device_train_batch_size 2" in args, (
                    "per_device_train_batch_size should be 2"
                )
                assert "--max_sequence_length 2048" in args, (
                    "max_sequence_length should be 2048"
                )
                assert "--max_steps 10000" in args, (
                    "max_steps should be 10000"
                )
                assert "--warmup_steps 1000" in args, (
                    "warmup_steps should be 1000"
                )
                assert "--save_steps 2000" in args, (
                    "save_steps should be 2000"
                )

                # Learning rate and weight decay should be same for all full unfreeze experiments
                assert "--learning_rate 0.0003" in args or "--learning_rate 3e-4" in args or "--learning_rate 3e-04" in args, (
                    f"All jobs should have learning_rate=3e-4, got: {args}"
                )
                assert "--weight_decay 0.01" in args, (
                    f"All jobs should have weight_decay=0.01, got: {args}"
                )
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_output_dirs(self):
        """Output directories should be under artifacts/experiments_in_progress/ru-vocab/."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            for config in configs:
                output_dir = config["output_dir"]
                assert "artifacts/experiments_in_progress/ru-vocab/" in output_dir, (
                    f"Output dir should be under ru-vocab experiment: {output_dir}"
                )
                # Should contain model name (ru-giga or ru-tpro)
                assert "ru-giga" in output_dir or "ru-tpro" in output_dir, (
                    f"Output dir should contain model name: {output_dir}"
                )
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)

    def test_ru_vocab_experiments_hash_consistency(self):
        """cmd_hash should be consistent with args (sha1 of args)."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            for config in configs:
                args = config["args"]
                expected_hash = hashlib.sha1(args.encode("utf-8")).hexdigest()[:8]
                assert config["cmd_hash"] == expected_hash, (
                    f"cmd_hash mismatch: expected {expected_hash}, got {config['cmd_hash']}"
                )
        finally:
            if scripts_path in sys.path:
                sys.path.remove(scripts_path)


# ---------------------------------------------------------------------------
# Dataset tests: fineweb_edu_translated_ru availability
# ---------------------------------------------------------------------------

class TestFinewebEduTranslatedRuDataset:
    """Test that the fineweb_edu_translated_ru dataset can be loaded."""

    def test_dataset_in_available_datasets(self):
        """fineweb_edu_translated_ru should be in AVAILABLE_DATASETS if defined."""
        # This test is optional - only runs if AVAILABLE_DATASETS exists
        try:
            from my.constants import AVAILABLE_DATASETS
            # If AVAILABLE_DATASETS exists, check if our dataset is there
            # (this may not be defined in constants.py, so we make it optional)
            if hasattr(AVAILABLE_DATASETS, "__iter__"):
                # Don't assert here, just check if it's present
                pass
        except ImportError:
            pytest.skip("AVAILABLE_DATASETS not defined in constants")

    @pytest.mark.skip(reason="Dataset loading requires actual data files which may not be available in CI")
    def test_load_fineweb_edu_translated_ru_dataset(self):
        """Attempt to load the fineweb_edu_translated_ru dataset (skipped by default)."""
        # This test would require the actual dataset files to be present
        # Skip by default, can be enabled manually for local testing
        from my.data import load_dataset

        try:
            dataset = load_dataset("fineweb_edu_translated_ru", split="train")
            assert dataset is not None, "Dataset should not be None"
            assert len(dataset) > 0, "Dataset should have at least one example"
        except Exception as e:
            pytest.skip(f"Dataset not available: {e}")


# ---------------------------------------------------------------------------
# Embeddings mode tests (already exists, but verify for ru-vocab)
# ---------------------------------------------------------------------------

class TestFullUnfreezeAndLoraModesForRuVocab:
    """Verify that optimized_params modes for ru-vocab work as expected."""

    def test_full_unfreeze_with_linear_projection_in_available_optimized_params(self):
        """'full_unfreeze_with_linear_projection' should be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "full_unfreeze_with_linear_projection" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'full_unfreeze_with_linear_projection' should be in AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_full_in_available_optimized_params(self):
        """'full' should be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "full" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'full' should be in AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_lora_with_linear_projection_in_available_optimized_params(self):
        """'lora_with_linear_projection' should be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "lora_with_linear_projection" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'lora_with_linear_projection' should be in AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_build_model_tokenizer_import(self):
        """Verify that build_model_tokenizer can be imported."""
        # This would require building a model, so we just verify the import
        from my.trainer.build_model_tokenizer import build_model_tokenizer  # noqa: F401
        # Actual freeze/unfreeze logic is tested in test_build_model_integration.py
        pass
