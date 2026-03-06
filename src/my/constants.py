from pathlib import Path
from types import MappingProxyType

RU_BENCHMARK_SUFFIX = "_ru"

BASELINE_MODELS = (
    'unsloth/Llama-3.2-1B',
    'unsloth/Llama-3.2-3B',
)

# PPL-based evaluation benchmarks
PPL_BENCHMARKS = (
    'arc',
    'hellaswag',
    'arc_ru',
    'hellaswag_ru',
    # 'winogrande',
)

# Generative Benchmarks
GEN_BENCHMARKS = (
    'mmlu_pro',
    'mmlu',
    'gsm8k',
    # 'piqa',
    'openbookqa',
)

ALL_BENCHMARKS = (
    *PPL_BENCHMARKS,
    *GEN_BENCHMARKS,
)

BENCHMARK_GROUPS = MappingProxyType({
    "all": ALL_BENCHMARKS,
    "ppl": PPL_BENCHMARKS,
    "gen": GEN_BENCHMARKS,
})

BENCHMARK_TO_EVAL_BATCH_SIZE = MappingProxyType({
    "arc": 256,
    "arc_ru": 256,
    "hellaswag": 512,
    "hellaswag_ru": 512,
    "winogrande": 256,
    # Generative
    "piqa": 256,
    "openbookqa": 256,
    "mmlu_pro": 256,
    "mmlu": 256,
    "gsm8k": 256,
})

BENCHMARK_TO_MAX_NEW_TOKENS = MappingProxyType({
    "mmlu_pro": 128,
    "mmlu": 128,
    "gsm8k": 128,
    "piqa": 128,
    "openbookqa": 128,
})

def is_generative_bench(benchmark_name):
    return benchmark_name in GEN_BENCHMARKS


def should_run_ru_benchmarks(checkpoint_path: Path | str) -> bool:
    """True if checkpoint is under original_models or ru-vocab experiment (run _ru benchmarks)."""
    path_str = str(Path(checkpoint_path).resolve())
    return "original_models" in path_str or "ru-vocab" in path_str


def benchmarks_for_checkpoint(checkpoint_path: Path | str, benchmark_group: tuple) -> tuple:
    """Return benchmarks to run for this checkpoint: exclude _ru unless original_models or ru-vocab."""
    if should_run_ru_benchmarks(checkpoint_path):
        return benchmark_group
    return tuple(b for b in benchmark_group if not b.endswith(RU_BENCHMARK_SUFFIX))