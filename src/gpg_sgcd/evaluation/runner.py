"""Core evaluation cycle coordinating GPG extraction, VLM decoding, and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from tqdm import tqdm

from gpg_sgcd.data.base import CaptionDataset
from gpg_sgcd.decoding.vlm_engine import VLMCaptionEngine
from gpg_sgcd.evaluation.caption_metrics import evaluate_captions, quick_overlap_score
from gpg_sgcd.graph.builder import GPGFramework
from gpg_sgcd.graph.filters import filter_edges_by_mode
from gpg_sgcd.graph.types import SpatialGraph


@dataclass
class QualitativeRecord:
    dataset: str
    image_name: str
    img_path: str
    generated: str
    ground_truth: str
    score: float
    graph: SpatialGraph


class EvaluationEngine:
    def __init__(self, gpg: GPGFramework, vlm: VLMCaptionEngine) -> None:
        self.gpg = gpg
        self.vlm = vlm
        self._graph_cache: Dict[str, SpatialGraph] = {}

    def get_or_build_graph(self, image_path: str) -> SpatialGraph:
        if image_path not in self._graph_cache:
            self._graph_cache[image_path] = self.gpg.build_gpg(image_path)
        return self._graph_cache[image_path]

    def run_cycle(
        self,
        dataset: CaptionDataset,
        lambda_val: float,
        num_images: int,
        desc: str = "Evaluating",
        use_penalty: bool = True,
        use_boost: bool = True,
        num_beams: int = 5,
        edge_filter_mode: str = "E4",
    ) -> Tuple[Dict[str, float], List[QualitativeRecord], Dict[str, List[str]], Dict[str, List[str]]]:
        samples = dataset.list_samples(limit=num_images)
        hypotheses: Dict[str, List[str]] = {}
        valid_refs: Dict[str, List[str]] = {}
        qual_records: List[QualitativeRecord] = []

        for sample in tqdm(samples, desc=desc):
            valid_refs[sample.image_name] = sample.references
            graph = self.get_or_build_graph(sample.image_path)
            filtered_edges = filter_edges_by_mode(graph, mode=edge_filter_mode)
            valid_spatial = {e.relation for e in filtered_edges}

            caption = self.vlm.generate_caption(
                image_path=sample.image_path,
                valid_spatial_words=valid_spatial,
                lambda_val=lambda_val,
                use_penalty=use_penalty,
                use_boost=use_boost,
                num_beams=num_beams,
            )

            hypotheses[sample.image_name] = [caption]
            qual_records.append(
                QualitativeRecord(
                    dataset=dataset.name,
                    image_name=sample.image_name,
                    img_path=sample.image_path,
                    generated=caption,
                    ground_truth=sample.references[0],
                    score=quick_overlap_score(caption, sample.references),
                    graph=graph,
                )
            )

        return evaluate_captions(hypotheses, valid_refs), qual_records, hypotheses, valid_refs
