"""Pipeline stages for the research loop."""

from .training import TrainingStage
from .evaluation import EvaluationStage
from .results import ResultsStage
from .hypothesis import HypothesisStage
from .planning import ExperimentPlanningStage
from .coding import CodingStage
from .testing import TestingStage
from .review import ReviewStage
from .analysis import AnalysisStage
from .reflection import ReflectionStage

__all__ = [
    "HypothesisStage",
    "ExperimentPlanningStage",
    "CodingStage",
    "TestingStage",
    "ReviewStage",
    "TrainingStage",
    "EvaluationStage",
    "ResultsStage",
    "AnalysisStage",
    "ReflectionStage",
]
