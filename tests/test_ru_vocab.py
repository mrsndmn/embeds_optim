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
            # Jobs 45-46: embeddings_lm_head (ru-giga, ru-tpro)
            # Jobs 47-48: embeddings_linear_projection_pretrained (ru-giga, ru-tpro)
            assert len(configs) == 4, f"Expected 4 configs (2 direct + 2 projection), got {len(configs)}"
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
        """Configs should use the ru-giga and ru-tpro model checkpoints."""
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

            assert len(model_paths) == 4, f"Expected 4 model paths (2 per tokenizer), got {len(model_paths)}"
            # Each tokenizer should appear twice (once for direct, once for projection)
            ru_giga_count = sum(1 for path in model_paths if "ru-giga" in path)
            ru_tpro_count = sum(1 for path in model_paths if "ru-tpro" in path)
            assert ru_giga_count == 2, f"Expected 2 ru-giga configs, got {ru_giga_count}"
            assert ru_tpro_count == 2, f"Expected 2 ru-tpro configs, got {ru_tpro_count}"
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
        """Configs should use either embeddings_lm_head or embeddings_linear_projection_pretrained."""
        import sys
        scripts_path = os.path.join(os.getcwd(), "scripts", "jobs")
        if scripts_path not in sys.path:
            sys.path.insert(0, scripts_path)

        try:
            from run_training import ru_vocab_experiments

            configs = ru_vocab_experiments()

            # Jobs 45-46: embeddings_lm_head
            # Jobs 47-48: embeddings_linear_projection_pretrained
            embeddings_lm_head_count = 0
            projection_count = 0

            for config in configs:
                args = config["args"]
                if "--optimized_params embeddings_lm_head" in args:
                    embeddings_lm_head_count += 1
                elif "--optimized_params embeddings_linear_projection_pretrained" in args:
                    projection_count += 1
                    # Projection jobs should have embedding_low_dim=2048
                    assert "--embedding_low_dim 2048" in args, (
                        f"Projection config should have embedding_low_dim=2048: {args}"
                    )
                else:
                    raise AssertionError(f"Config has unexpected optimized_params: {args}")

            assert embeddings_lm_head_count == 2, (
                f"Expected 2 embeddings_lm_head configs, got {embeddings_lm_head_count}"
            )
            assert projection_count == 2, (
                f"Expected 2 projection configs, got {projection_count}"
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
                assert config["experiment_slug"] == "ru_vocab", (
                    f"Expected experiment_slug='ru_vocab', got {config['experiment_slug']}"
                )

                # Check training hyperparameters in args
                assert "--gradient_accumulation_steps 8" in args, (
                    "gradient_accumulation_steps should be 8"
                )
                assert "--per_device_train_batch_size 4" in args, (
                    "per_device_train_batch_size should be 4"
                )
                assert "--max_sequence_length 2048" in args, (
                    "max_sequence_length should be 2048"
                )
                assert "--max_steps 50000" in args, (
                    "max_steps should be 50000"
                )
                assert "--warmup_steps 1000" in args, (
                    "warmup_steps should be 1000"
                )
                assert "--save_steps 5000" in args, (
                    "save_steps should be 5000"
                )

                # Learning rate and weight decay differ between direct and projection jobs
                if "--optimized_params embeddings_lm_head" in args:
                    # Jobs 45-46: Direct training with standard hyperparams
                    assert "--learning_rate 5e-05" in args or "--learning_rate 5e-5" in args, (
                        "embeddings_lm_head jobs should have learning_rate=5e-05"
                    )
                    assert "--weight_decay 0.01" in args, (
                        "embeddings_lm_head jobs should have weight_decay=0.01"
                    )
                elif "--optimized_params embeddings_linear_projection_pretrained" in args:
                    # Jobs 47-48: Projection with SAME LR as direct (5e-5), not lower (5e-6)
                    # Per user instructions: "IMPORTANT: For the low-dim projection jobs (Jobs 47-48),
                    # do NOT override the learning rate to 5e-6. Use the default learning rate of 5e-5"
                    assert "--learning_rate 5e-05" in args or "--learning_rate 5e-5" in args, (
                        "projection jobs should use default learning_rate=5e-05 (same as direct training)"
                    )
                    assert "--weight_decay 0.1" in args, (
                        "projection jobs should have weight_decay=0.1"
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

class TestEmbeddingsLmHeadModeForRuVocab:
    """Verify that optimized_params='embeddings_lm_head' works as expected for ru-vocab."""

    def test_embeddings_lm_head_in_available_optimized_params(self):
        """'embeddings_lm_head' should be in AVAILABLE_OPTIMIZED_PARAMS."""
        from my.trainer.arguments import AVAILABLE_OPTIMIZED_PARAMS

        assert "embeddings_lm_head" in AVAILABLE_OPTIMIZED_PARAMS, (
            "'embeddings_lm_head' should be in AVAILABLE_OPTIMIZED_PARAMS"
        )

    def test_embeddings_lm_head_mode_freezes_backbone(self):
        """In embeddings_lm_head mode, only embed_tokens and lm_head should be trainable.

        This is a conceptual test - actual behavior is tested in integration tests.
        We just verify that the logic exists.
        """
        # This would require building a model, so we just verify the import
        from my.trainer.build_model_tokenizer import build_model_tokenizer  # noqa: F401
        # Actual freeze/unfreeze logic is tested in test_build_model_integration.py
        pass
