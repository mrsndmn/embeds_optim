from types import MappingProxyType

BASELINE_MODELS = (
    'unsloth/Llama-3.2-1B',
    'unsloth/Llama-3.2-3B',
)

# PPL-based evaluation benchmarks
PPL_BENCHMARKS = (
    'arc',
    'hellaswag',
)

# Generative Benchmarks
GEN_BENCHMARKS = (
    'mmlu_pro',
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