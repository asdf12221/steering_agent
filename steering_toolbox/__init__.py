"""Composable inference-time steering primitives for LLMs and VLMs."""
from .artifacts import SteeringArtifact
from .estimators import ActAddEstimator, CAAEstimator, RidgeDirectionEstimator
from .gates import AlwaysOnGate, AndGate, BenefitPredictorGate, CallableGate, OrGate, ThresholdGate
from .pipeline import SteeringPipeline, SteeringRule
from .transforms import AdditiveTransform, ProjectionRemovalTransform, SAEFeatureTransform, apply_logit_bias
from .types import SteeringContext

__all__ = [
    "SteeringArtifact", "ActAddEstimator", "CAAEstimator", "RidgeDirectionEstimator",
    "AlwaysOnGate", "AndGate", "OrGate", "CallableGate", "BenefitPredictorGate", "ThresholdGate",
    "SteeringPipeline", "SteeringRule",
    "AdditiveTransform", "ProjectionRemovalTransform", "SAEFeatureTransform", "apply_logit_bias",
    "SteeringContext",
]
__version__ = "0.1.0"
