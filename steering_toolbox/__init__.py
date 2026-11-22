"""Composable inference-time steering primitives for LLMs and VLMs."""
from .artifacts import SteeringArtifact
from .estimators import (
    ActAddEstimator, CAAEstimator, CASTArtifact, CASTEstimator,
    ITIHeadArtifact, ITIHeadEstimator, LinearProbeArtifact,
    PairedStateMapEstimator, RidgeDirectionEstimator, RidgeProbeEstimator,
)
from .gates import AlwaysOnGate, AndGate, BenefitPredictorGate, CallableGate, LinearProbeGate, OrGate, ThresholdGate
from .pipeline import SteeringPipeline, SteeringRule
from .transforms import (
    AdditiveTransform, HeadwiseAdditiveTransform, LowRankInterventionTransform,
    NormPreservingRotationTransform, ProjectionRemovalTransform,
    SAEFeatureTransform, TokenAdaptiveAdditiveTransform, apply_logit_bias,
)
from .types import SteeringContext

__all__ = [
    "SteeringArtifact", "ActAddEstimator", "CAAEstimator", "RidgeDirectionEstimator",
    "RidgeProbeEstimator", "LinearProbeArtifact", "CASTEstimator", "CASTArtifact",
    "ITIHeadEstimator", "ITIHeadArtifact", "PairedStateMapEstimator",
    "AlwaysOnGate", "AndGate", "OrGate", "CallableGate", "BenefitPredictorGate", "ThresholdGate", "LinearProbeGate",
    "SteeringPipeline", "SteeringRule",
    "AdditiveTransform", "ProjectionRemovalTransform", "HeadwiseAdditiveTransform",
    "TokenAdaptiveAdditiveTransform", "NormPreservingRotationTransform",
    "LowRankInterventionTransform", "SAEFeatureTransform", "apply_logit_bias",
    "SteeringContext",
]
__version__ = "0.1.0"
