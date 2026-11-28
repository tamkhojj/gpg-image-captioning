"""Grounding DINO open-vocabulary object detector wrapper."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from gpg_sgcd.config.schema import GroundingDINOConfig
from gpg_sgcd.patches.transformers_compat import apply_grounding_dino_patches

logger = logging.getLogger(__name__)


class GroundingDINODetector:
    def __init__(self, cfg: GroundingDINOConfig) -> None:
        self.cfg = cfg
        apply_grounding_dino_patches(cfg.repo_path)

        if not Path(cfg.config_path).exists():
            raise FileNotFoundError(
                f"Grounding DINO config not found at '{cfg.config_path}'. Run 'bash scripts/setup_env.sh'."
            )
        if not Path(cfg.checkpoint_path).exists():
            raise FileNotFoundError(
                f"Grounding DINO weights not found at '{cfg.checkpoint_path}'. Run 'bash scripts/download_weights.sh'."
            )

        from groundingdino.util.inference import load_model

        logger.info("Loading Grounding DINO from %s", cfg.checkpoint_path)
        self.model = load_model(str(cfg.config_path), str(cfg.checkpoint_path))

    def detect(
        self,
        image_path: str,
        text_prompt: str,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        from groundingdino.util.inference import load_image, predict

        _, image_tensor = load_image(str(image_path))
        boxes, logits, phrases = predict(
            model=self.model,
            image=image_tensor,
            caption=text_prompt,
            box_threshold=box_threshold if box_threshold is not None else self.cfg.box_threshold,
            text_threshold=text_threshold if text_threshold is not None else self.cfg.text_threshold,
        )
        return boxes.detach().cpu().numpy(), logits.detach().cpu().numpy(), list(phrases)
