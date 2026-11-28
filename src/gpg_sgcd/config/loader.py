"""YAML and environment variable configuration loader for GPG-SGCD."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args: Any, **kwargs: Any) -> bool:
        return False

from gpg_sgcd.config.schema import (
    DatasetEntryConfig,
    ExperimentsConfig,
    GeometryConfig,
    GroundingDINOConfig,
    LogitInterventionConfig,
    MasterConfig,
    ModelConfig,
    ProjectConfig,
    VLMConfig,
    VocabularyConfig,
)


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_env_override(current_value: str, env_var_name: str) -> str:
    env_val = os.getenv(env_var_name, "").strip() if env_var_name else ""
    return env_val if env_val else current_value.strip()


def load_config(config_path: str = "configs/default.yaml", env_file: Optional[str] = ".env") -> MasterConfig:
    if env_file and Path(env_file).exists():
        load_dotenv(env_file)

    default_path = Path(config_path)
    base_dir = default_path.parent.parent if default_path.parent.name == "configs" else Path(".")
    raw_default = _read_yaml(default_path)
    includes = raw_default.get("includes", {})

    raw_datasets = _read_yaml(base_dir / includes.get("datasets", "configs/datasets.yaml"))
    raw_model = _read_yaml(base_dir / includes.get("model", "configs/model.yaml"))
    raw_geometry = _read_yaml(base_dir / includes.get("geometry", "configs/gpg_geometry.yaml"))
    raw_exp = _read_yaml(base_dir / includes.get("experiments", "configs/experiments.yaml"))

    project_cfg = ProjectConfig(**raw_default.get("project", {}))

    datasets_cfg: Dict[str, DatasetEntryConfig] = {}
    for key, entry in raw_datasets.get("datasets", {}).items():
        ds_entry = DatasetEntryConfig(**entry)
        ds_entry.images_dir = _resolve_env_override(ds_entry.images_dir, ds_entry.env_images_var)
        ds_entry.captions_path = _resolve_env_override(ds_entry.captions_path, ds_entry.env_captions_var)
        datasets_cfg[key] = ds_entry

    gdino_cfg = GroundingDINOConfig(**raw_model.get("grounding_dino", {}))
    gdino_cfg.repo_path = _resolve_env_override(gdino_cfg.repo_path, "GROUNDING_DINO_REPO")
    gdino_cfg.config_path = _resolve_env_override(gdino_cfg.config_path, "GROUNDING_DINO_CONFIG")
    gdino_cfg.checkpoint_path = _resolve_env_override(gdino_cfg.checkpoint_path, "GROUNDING_DINO_WEIGHTS")

    model_cfg = ModelConfig(
        grounding_dino=gdino_cfg,
        vlm=VLMConfig(**raw_model.get("vlm", {})),
        logit_intervention=LogitInterventionConfig(**raw_model.get("logit_intervention", {})),
    )

    geometry_cfg = GeometryConfig(**raw_geometry.get("geometry", {}))
    vocab_cfg = VocabularyConfig(**raw_geometry.get("vocabularies", {}))

    common = raw_exp.get("common", {})
    e1 = raw_exp.get("exp1_hyperparameter", {})
    e2 = raw_exp.get("exp2_decoding", {})
    e3 = raw_exp.get("exp3_deep_ablation", {})
    e4 = raw_exp.get("exp4_component_ablation", {})
    e5 = raw_exp.get("exp5_spatial_accuracy", {})
    e67 = raw_exp.get("exp6_and_7_graph_stats", {})
    e8 = raw_exp.get("exp8_gpg_visualization", {})
    e9 = raw_exp.get("exp9_case_studies", {})

    exp_cfg = ExperimentsConfig(
        num_test_images=int(common.get("num_test_images", 20)),
        default_num_beams=int(common.get("default_num_beams", 5)),
        exp1_lambdas=list(e1.get("lambdas", [0.0, 0.5, 1.0, 2.0])),
        exp1_num_beams=int(e1.get("num_beams", 5)),
        exp2_beams_grid=list(e2.get("beams_grid", [])),
        exp3_num_beams=int(e3.get("num_beams", 5)),
        exp3_modes=list(e3.get("modes", [])),
        exp4_num_beams=int(e4.get("num_beams", 5)),
        exp4_configs=list(e4.get("configs", [])),
        exp5_num_beams=int(e5.get("num_beams", 5)),
        exp6_7_num_scan_images=int(e67.get("num_scan_images", 100)),
        exp8_scan_limit=int(e8.get("scan_limit", 400)),
        exp8_max_show_per_dataset=int(e8.get("max_show_per_dataset", 3)),
        exp8_min_objects=int(e8.get("min_objects", 3)),
        exp8_max_objects=int(e8.get("max_objects", 4)),
        exp8_box_threshold=float(e8.get("box_threshold", 0.40)),
        exp8_text_threshold=float(e8.get("text_threshold", 0.30)),
        exp9_cases_per_dataset=int(e9.get("cases_per_dataset", 2)),
    )

    return MasterConfig(
        project=project_cfg,
        datasets=datasets_cfg,
        model=model_cfg,
        geometry=geometry_cfg,
        vocabularies=vocab_cfg,
        experiments=exp_cfg,
    )
