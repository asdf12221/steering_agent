"""Composable steering primitives and fixed task-level policy construction."""
from .artifacts import SteeringArtifact
from .estimators import (
    ActAddEstimator, CAAEstimator, CASTArtifact, CASTEstimator,
    ITIHeadArtifact, ITIHeadEstimator, LinearProbeArtifact,
    PairedStateMapEstimator, RidgeDirectionEstimator, RidgeProbeEstimator,
)
from .gates import (
    AlwaysOnGate, AndGate, BenefitPredictorGate, CallableGate,
    LinearProbeGate, OrGate, ThresholdGate,
)
from .pipeline import SteeringPipeline, SteeringRule
from .transforms import (
    AdditiveTransform, HeadwiseAdditiveTransform, LowRankInterventionTransform,
    NormPreservingRotationTransform, ProjectionRemovalTransform,
    SAEFeatureTransform, TokenAdaptiveAdditiveTransform, apply_logit_bias,
)
from .types import SteeringContext
from .task_adapter import DatasetSchema, DatasetSplits, TaskProfile, load_records, split_experiment_records
from .construction import (
    FrozenPolicyBuilder, FrozenPolicyBuildResult, GridSearchResult,
    SteeringCandidate, build_caa_direction, build_labeled_direction,
    collect_activations, fit_caa_replicates, grid_search_frozen_policy,
    summarize_direction_stability,
)
from .policy import FrozenSteeringPolicy, paired_score_report, validate_frozen_policy
from .runtime import frozen_steering_session, generate_with_frozen_policy

__all__ = [
    "SteeringArtifact", "ActAddEstimator", "CAAEstimator", "RidgeDirectionEstimator",
    "RidgeProbeEstimator", "LinearProbeArtifact", "CASTEstimator", "CASTArtifact",
    "ITIHeadEstimator", "ITIHeadArtifact", "PairedStateMapEstimator",
    "AlwaysOnGate", "AndGate", "OrGate", "CallableGate", "BenefitPredictorGate",
    "ThresholdGate", "LinearProbeGate", "SteeringPipeline", "SteeringRule",
    "AdditiveTransform", "ProjectionRemovalTransform", "HeadwiseAdditiveTransform",
    "TokenAdaptiveAdditiveTransform", "NormPreservingRotationTransform",
    "LowRankInterventionTransform", "SAEFeatureTransform", "apply_logit_bias",
    "SteeringContext", "DatasetSchema", "DatasetSplits", "TaskProfile",
    "load_records", "split_experiment_records", "collect_activations",
    "build_caa_direction", "build_labeled_direction", "fit_caa_replicates",
    "summarize_direction_stability", "SteeringCandidate", "GridSearchResult",
    "grid_search_frozen_policy", "FrozenPolicyBuilder", "FrozenPolicyBuildResult",
    "FrozenSteeringPolicy", "paired_score_report", "validate_frozen_policy",
    "frozen_steering_session", "generate_with_frozen_policy",
]
__version__ = "0.2.0"
