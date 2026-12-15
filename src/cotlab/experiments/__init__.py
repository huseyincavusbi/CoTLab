"""Experiments module."""

from .activation_compare import ActivationCompareExperiment
from .activation_patching import ActivationPatchingExperiment
from .attention_analysis import AttentionAnalysisExperiment
from .classification import ClassificationExperiment
from .composite_shift_detector import CompositeShiftDetectorExperiment
from .confabulation_analysis import ConfabulationAnalysisExperiment
from .confidence_mediation import ConfidenceMediationExperiment
from .confidence_regulation import ConfidenceRegulationExperiment
from .cot_ablation import CoTAblationExperiment
from .cot_faithfulness import CoTFaithfulnessExperiment
from .cot_heads import CoTHeadsExperiment
from .entropy_neuron_overlap import EntropyNeuronOverlapExperiment
from .full_layer_cot import FullLayerCoTExperiment
from .full_layer_patching import FullLayerPatchingExperiment
from .h_neuron_analysis import HNeuronAnalysisExperiment
from .jacobian_lens import JacobianLensExperiment
from .logit_lens import LogitLensExperiment
from .multi_head_cot import MultiHeadCoTExperiment
from .multi_head_patching import MultiHeadPatchingExperiment
from .probe_confidence import ProbeConfidenceExperiment
from .probing_classifier import ProbingClassifierExperiment
from .residual_norm_ood import ResidualNormOODExperiment
from .sae_feature_analysis import SAEFeatureAnalysisExperiment
from .sae_feature_neuron_overlap import SAEFeatureNeuronOverlapExperiment
from .safety_neurons import SafetyNeuronsExperiment
from .steering_vectors import SteeringVectorsExperiment
from .sycophancy_heads import SycophancyHeadsExperiment

__all__ = [
    "HNeuronAnalysisExperiment",
    "ConfabulationAnalysisExperiment",
    "EntropyNeuronOverlapExperiment",
    "SAEFeatureNeuronOverlapExperiment",
    "SafetyNeuronsExperiment",
    "CompositeShiftDetectorExperiment",
    "ConfidenceMediationExperiment",
    "ConfidenceRegulationExperiment",
    "CoTAblationExperiment",
    "CoTFaithfulnessExperiment",
    "ActivationPatchingExperiment",
    "ActivationCompareExperiment",
    "AttentionAnalysisExperiment",
    "ProbeConfidenceExperiment",
    "ProbingClassifierExperiment",
    "ClassificationExperiment",
    "ResidualNormOODExperiment",
    "SAEFeatureAnalysisExperiment",
    "SycophancyHeadsExperiment",
    "MultiHeadPatchingExperiment",
    "FullLayerPatchingExperiment",
    "SteeringVectorsExperiment",
    "CoTHeadsExperiment",
    "LogitLensExperiment",
    "JacobianLensExperiment",
    "MultiHeadCoTExperiment",
    "FullLayerCoTExperiment",
]
