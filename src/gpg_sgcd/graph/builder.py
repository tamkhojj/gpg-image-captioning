"""Geometric Partial Graph (GPG) builder combining Grounding DINO and 2D spatial logic."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from gpg_sgcd.config.schema import GeometryConfig, GroundingDINOConfig, VocabularyConfig
from gpg_sgcd.graph.detector import GroundingDINODetector
from gpg_sgcd.graph.geometry import compute_pair_relations, cxcywh_to_xyxy
from gpg_sgcd.graph.types import GraphNode, SpatialGraph
from gpg_sgcd.graph.vocabulary import clean_detection_phrase

logger = logging.getLogger(__name__)


class GPGFramework:
    def __init__(
        self,
        gdino_cfg: GroundingDINOConfig,
        geom_cfg: GeometryConfig,
        vocab_cfg: VocabularyConfig,
        detector: Optional[GroundingDINODetector] = None,
    ) -> None:
        self.gdino_cfg = gdino_cfg
        self.geom_cfg = geom_cfg
        self.vocab_cfg = vocab_cfg
        self.detector = detector or GroundingDINODetector(gdino_cfg)

    def build_gpg(
        self,
        image_path: str,
        text_prompt: Optional[str] = None,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        max_nodes: Optional[int] = None,
    ) -> SpatialGraph:
        prompt = text_prompt or self.vocab_cfg.detection_prompt
        k_limit = max_nodes if max_nodes is not None else self.gdino_cfg.max_nodes

        graph = SpatialGraph(image_path=str(image_path))
        try:
            boxes_np, scores_np, phrases = self.detector.detect(
                image_path=str(image_path),
                text_prompt=prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
            )
            num_det = len(boxes_np)
            if num_det == 0:
                return graph

            top_k = min(k_limit, num_det)
            top_indices = np.argsort(scores_np)[-top_k:][::-1]

            for new_id, orig_i in enumerate(top_indices):
                cx, cy, w, h = boxes_np[orig_i]
                bbox = cxcywh_to_xyxy(float(cx), float(cy), float(w), float(h))
                graph.nodes.append(
                    GraphNode(
                        node_id=new_id,
                        label=clean_detection_phrase(phrases[orig_i]),
                        score=float(scores_np[orig_i]),
                        box=bbox,
                    )
                )

            if top_k >= 2:
                for i in range(top_k):
                    for j in range(top_k):
                        if i == j:
                            continue
                        t_edges, d_edges = compute_pair_relations(
                            i=i, b_i=graph.nodes[i].box, j=j, b_j=graph.nodes[j].box, geom_cfg=self.geom_cfg
                        )
                        graph.topo_edges.extend(t_edges)
                        graph.dir_edges.extend(d_edges)
        except Exception as exc:
            logger.debug("GPG construction warning on %s: %s", image_path, exc)

        return graph
