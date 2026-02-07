from transformers import AutoModelForCausalLM

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters


if __name__ == '__main__':

    MODEL_NAME = "/tmp/experiments/llama_test/checkpoint-16"
    BENCHMARKS = "arc:easy"

    evaluation_tracker = EvaluationTracker(output_dir="./results")
    pipeline_params = PipelineParameters(
        launcher_type=ParallelismManager.NONE,
        # max_samples=max_samples,
    )

    model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, device_map="auto"
    )
    config = TransformersModelConfig(model_name=MODEL_NAME)
    model = TransformersModel.from_model(model, config)

    pipeline = Pipeline(
        model=model,
        pipeline_parameters=pipeline_params,
        evaluation_tracker=evaluation_tracker,
        tasks=BENCHMARKS,
    )

    results = pipeline.evaluate()
    pipeline.show_results()
    results = pipeline.get_results()