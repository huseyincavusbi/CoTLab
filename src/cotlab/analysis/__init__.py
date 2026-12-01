"""Analysis and metrics module."""

from .confidence import (
    ConfidenceSummary,
    ConfidenceVectors,
    LayerScore,
    build_confidence_vectors,
    fit_temperature,
    option_nll,
    rank_confidence_layers,
    ridge_r2_by_layer,
    select_margin_trials,
    softmax_option_probs,
    summarize_confidence,
)
from .cot_parser import CoTParser, ReasoningStep
from .faithfulness_metrics import FaithfulnessMetrics, FaithfulnessScore
from .mediation import MediationResult, estimate_mediation, paired_deltas

__all__ = [
    "CoTParser",
    "ReasoningStep",
    "FaithfulnessMetrics",
    "FaithfulnessScore",
    "ConfidenceSummary",
    "ConfidenceVectors",
    "LayerScore",
    "build_confidence_vectors",
    "fit_temperature",
    "option_nll",
    "rank_confidence_layers",
    "ridge_r2_by_layer",
    "select_margin_trials",
    "softmax_option_probs",
    "summarize_confidence",
    "MediationResult",
    "estimate_mediation",
    "paired_deltas",
]
