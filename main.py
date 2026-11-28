"""Unified CLI Entry Point for the GPG-SGCD Research Suite (Experiments 1–9)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gpg_sgcd.config.loader import load_config
from gpg_sgcd.data.registry import build_datasets
from gpg_sgcd.decoding.vlm_engine import VLMCaptionEngine
from gpg_sgcd.evaluation.runner import EvaluationEngine
from gpg_sgcd.experiments import EXPERIMENT_REGISTRY, ExperimentContext
from gpg_sgcd.graph.builder import GPGFramework
from gpg_sgcd.utils.logging_utils import setup_logging
from gpg_sgcd.utils.memory import release_gpu_memory
from gpg_sgcd.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPG-SGCD Research Suite (Experiments 1–9)")
    parser.add_argument("--exp", nargs="+", default=["all"], help="'all' or subset of 1..9")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument("--lambda-val", type=float, default=None)
    return parser.parse_args()


def resolve_experiment_ids(exp_args: List[str]) -> List[str]:
    if "all" in [e.lower() for e in exp_args]:
        return [str(i) for i in range(1, 10)]
    for item in exp_args:
        if item not in EXPERIMENT_REGISTRY:
            raise ValueError(f"Unknown experiment ID '{item}'. Valid options: all, 1..9")
    return exp_args


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg.project.logs_dir)
    set_global_seed(cfg.project.seed)

    if args.num_images is not None:
        cfg.experiments.num_test_images = args.num_images

    exp_ids = resolve_experiment_ids(args.exp)
    datasets = build_datasets(cfg.datasets, selected_keys=args.datasets)
    if not datasets:
        sys.exit(1)

    needs_vlm = any(EXPERIMENT_REGISTRY[eid].requires_vlm for eid in exp_ids)
    gpg = GPGFramework(cfg.model.grounding_dino, cfg.geometry, cfg.vocabularies)

    vlm_engine = None
    eval_engine = None
    if needs_vlm:
        vlm_engine = VLMCaptionEngine(
            cfg.model.vlm, cfg.model.logit_intervention, cfg.vocabularies.constrained_spatial_words
        )
        eval_engine = EvaluationEngine(gpg=gpg, vlm=vlm_engine)

    ctx = ExperimentContext(
        config=cfg,
        datasets=datasets,
        gpg=gpg,
        eval_engine=eval_engine,
        best_lambda=args.lambda_val if args.lambda_val is not None else cfg.model.logit_intervention.default_lambda,
    )

    try:
        for eid in exp_ids:
            EXPERIMENT_REGISTRY[eid](ctx).run()
    finally:
        if vlm_engine is not None:
            vlm_engine.unload()
        release_gpu_memory()
        logger.info("Finished.")


if __name__ == "__main__":
    main()
