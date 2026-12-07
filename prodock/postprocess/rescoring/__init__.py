"""Multiple fixed-pose scoring methods, provenance and explicit rank consensus."""

from .experimental import LearnedRescoringPipeline, available_learned_methods
from .core import RescoringPipeline, RescoringResult, available_methods, rank_consensus

__all__ = [
    "CompoundRanker",
    "RescoringPipeline",
    "LearnedRescoringPipeline",
    "available_learned_methods",
    "RescoringResult",
    "available_methods",
    "rank_consensus",
]


def __getattr__(name):
    if name == "CompoundRanker":
        from .gradient_boosting import CompoundRanker

        return CompoundRanker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
