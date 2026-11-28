"""Experiment 8: Top-3 COCO & Top-3 Flickr30k BBox + Topological GPG Visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from gpg_sgcd.evaluation.graph_metrics import score_single_graph_against_gt
from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.visualization.gpg_visualizer import draw_gpg_bbox_and_topology


class Exp8GPGVisualization(BaseExperiment):
    experiment_id = "8"
    title = "Top-3 COCO & Flickr30k BBox + Topological GPG Visualizations (3-4 Objects)"
    requires_vlm = False

    def run(self) -> Dict[str, List[str]]:
        self.log_banner()
        cfg = self.ctx.config
        e8 = cfg.experiments
        saved_paths: Dict[str, List[str]] = {}

        for ds in self.ctx.datasets:
            samples = ds.list_samples(limit=e8.exp8_scan_limit)
            candidates = []

            for sample in tqdm(samples, desc=f"Exp8 Scanning {ds.name}"):
                graph = self.ctx.gpg.build_gpg(
                    image_path=sample.image_path,
                    box_threshold=e8.exp8_box_threshold,
                    text_threshold=e8.exp8_text_threshold,
                    max_nodes=e8.exp8_max_objects,
                )
                if not (e8.exp8_min_objects <= len(graph.nodes) <= e8.exp8_max_objects):
                    continue
                rel_set = graph.topo_relation_types
                if not rel_set:
                    continue

                node_acc, edge_acc = score_single_graph_against_gt(graph, sample.references)
                avg_conf = float(np.mean([n.score for n in graph.nodes]))

                if {"inside", "containing", "overlap", "disjoint"}.issubset(rel_set):
                    topo_tier = 3
                elif ({"inside", "containing"} & rel_set) and ({"overlap", "disjoint"} & rel_set):
                    topo_tier = 2
                elif len(rel_set) >= 2:
                    topo_tier = 1
                else:
                    topo_tier = 0

                candidates.append({
                    "image_name": sample.image_name,
                    "graph": graph,
                    "topo_tier": topo_tier,
                    "node_acc": node_acc,
                    "avg_conf": avg_conf,
                    "acc_score": 0.45 * node_acc + 0.35 * avg_conf + 0.20 * edge_acc,
                })

            candidates.sort(key=lambda x: (x["topo_tier"], x["acc_score"], x["avg_conf"]), reverse=True)
            saved_paths[ds.name] = []
            for rank, item in enumerate(candidates[:e8.exp8_max_show_per_dataset], start=1):
                out_file = Path(cfg.project.figures_dir) / f"gpg_exp8_topo_bbox_{ds.name}_{rank}.png"
                draw_gpg_bbox_and_topology(
                    graph=item["graph"], ds_name=ds.name, save_path=out_file,
                    node_acc=item["node_acc"], avg_conf=item["avg_conf"],
                )
                saved_paths[ds.name].append(str(out_file))

        return saved_paths
