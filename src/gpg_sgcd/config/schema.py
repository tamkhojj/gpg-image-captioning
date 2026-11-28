"""Typed dataclass schemas for all GPG-SGCD configuration files."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ProjectConfig:
    name: str = "GPG-SGCD"
    seed: int = 42
    device: str = "cuda"
    output_dir: str = "./outputs"
    tables_dir: str = "./outputs/tables"
    figures_dir: str = "./outputs/figures"
    logs_dir: str = "./outputs/logs"


@dataclass
class DatasetEntryConfig:
    name: str
    enabled: bool = True
    images_dir: str = ""
    captions_path: str = ""
    env_images_var: str = ""
    env_captions_var: str = ""


@dataclass
class GroundingDINOConfig:
    repo_path: str = "./third_party/GroundingDINO"
    config_path: str = "./third_party/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    checkpoint_path: str = "./weights/groundingdino_swint_ogc.pth"
    box_threshold: float = 0.35
    text_threshold: float = 0.30
    max_nodes: int = 8


@dataclass
class VLMConfig:
    model_id: str = "Qwen/Qwen2-VL-2B-Instruct"
    torch_dtype: str = "float16"
    device_map: str = "auto"
    trust_remote_code: bool = True
    prompt_template: str = "Generate a short, single sentence caption for this image."
    max_new_tokens: int = 30
    do_sample: bool = False


@dataclass
class LogitInterventionConfig:
    default_lambda: float = 1.0
    penalty_alpha: float = 5.0
    boost_alpha: float = 0.5


@dataclass
class ModelConfig:
    grounding_dino: GroundingDINOConfig = field(default_factory=GroundingDINOConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    logit_intervention: LogitInterventionConfig = field(default_factory=LogitInterventionConfig)


@dataclass
class GeometryConfig:
    ioa_containment_threshold: float = 0.70
    iou_overlap_threshold: float = 0.05
    iou_directional_max: float = 0.25
    dominant_axis_delta: float = 0.05


@dataclass
class VocabularyConfig:
    detection_prompt: str = (
        "person . dog . cat . animal . car . bicycle . vehicle . chair . table . "
        "couch . bench . furniture . bag . cup . bottle . laptop . monitor . book . food ."
    )
    topological_relations: List[str] = field(
        default_factory=lambda: ["inside", "containing", "overlap", "disjoint"]
    )
    directional_relations: List[str] = field(
        default_factory=lambda: ["left", "right", "above", "below"]
    )
    constrained_spatial_words: List[str] = field(
        default_factory=lambda: ["left", "right", "above", "below", "inside"]
    )
    spatial_eval_vocab: List[str] = field(
        default_factory=lambda: [
            "left", "right", "above", "below", "inside", "on", "under",
            "next to", "near", "in front of", "behind",
        ]
    )


@dataclass
class ExperimentsConfig:
    num_test_images: int = 20
    default_num_beams: int = 5
    exp1_lambdas: List[float] = field(default_factory=lambda: [0.0, 0.5, 1.0, 2.0])
    exp1_num_beams: int = 5
    exp2_beams_grid: List[Dict[str, Any]] = field(default_factory=list)
    exp3_num_beams: int = 5
    exp3_modes: List[Dict[str, Any]] = field(default_factory=list)
    exp4_num_beams: int = 5
    exp4_configs: List[Dict[str, Any]] = field(default_factory=list)
    exp5_num_beams: int = 5
    exp6_7_num_scan_images: int = 100
    exp8_scan_limit: int = 400
    exp8_max_show_per_dataset: int = 3
    exp8_min_objects: int = 3
    exp8_max_objects: int = 4
    exp8_box_threshold: float = 0.40
    exp8_text_threshold: float = 0.30
    exp9_cases_per_dataset: int = 2


@dataclass
class MasterConfig:
    project: ProjectConfig
    datasets: Dict[str, DatasetEntryConfig]
    model: ModelConfig
    geometry: GeometryConfig
    vocabularies: VocabularyConfig
    experiments: ExperimentsConfig
