from gpg_sgcd.experiments.base import BaseExperiment, ExperimentContext
from gpg_sgcd.experiments.exp1_hyperparameter import Exp1HyperparameterSensitivity
from gpg_sgcd.experiments.exp2_decoding_strategy import Exp2DecodingStrategy
from gpg_sgcd.experiments.exp3_deep_ablation import Exp3DeepAblation
from gpg_sgcd.experiments.exp4_component_ablation import Exp4ComponentAblation
from gpg_sgcd.experiments.exp5_spatial_accuracy import Exp5SpatialLexicalAccuracy
from gpg_sgcd.experiments.exp6_graph_accuracy import Exp6GraphAccuracy
from gpg_sgcd.experiments.exp7_graph_coverage import Exp7GraphCoverage
from gpg_sgcd.experiments.exp8_gpg_visualization import Exp8GPGVisualization
from gpg_sgcd.experiments.exp9_case_studies import Exp9CaseStudies

EXPERIMENT_REGISTRY = {
    "1": Exp1HyperparameterSensitivity,
    "2": Exp2DecodingStrategy,
    "3": Exp3DeepAblation,
    "4": Exp4ComponentAblation,
    "5": Exp5SpatialLexicalAccuracy,
    "6": Exp6GraphAccuracy,
    "7": Exp7GraphCoverage,
    "8": Exp8GPGVisualization,
    "9": Exp9CaseStudies,
}

__all__ = [
    "BaseExperiment", "ExperimentContext", "EXPERIMENT_REGISTRY",
    "Exp1HyperparameterSensitivity", "Exp2DecodingStrategy", "Exp3DeepAblation",
    "Exp4ComponentAblation", "Exp5SpatialLexicalAccuracy", "Exp6GraphAccuracy",
    "Exp7GraphCoverage", "Exp8GPGVisualization", "Exp9CaseStudies",
]
