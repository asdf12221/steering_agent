"""Composable inference-time steering primitives for LLMs and VLMs."""
from .estimators import ActAddEstimator, CAAEstimator, RidgeDirectionEstimator
from .gates import AlwaysOnGate, BenefitPredictorGate, ThresholdGate
from .pipeline import SteeringPipeline, SteeringRule
from .transforms import AdditiveTransform, ProjectionRemovalTransform, SAEFeatureTransform

__all__ = [
    "ActAddEstimator", "CAAEstimator", "RidgeDirectionEstimator",
    "AlwaysOnGate", "BenefitPredictorGate", "ThresholdGate",
    "SteeringPipeline", "SteeringRule",
    "AdditiveTransform", "ProjectionRemovalTransform", "SAEFeatureTransform",
]
__version__ = "0.1.0"
