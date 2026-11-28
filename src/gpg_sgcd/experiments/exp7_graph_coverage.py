"""Experiment 7: GPG Graph Coverage Statistics (Nodes, Edges, Density, Topo/Dir Ratio)."""

from __future__ import annotations

import pandas as pd
from tqdm import tqdm

from gpg_sgcd.evaluation.graph_metrics import compute_graph_accuracy_and_coverage
from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report


class Exp7GraphCoverage(BaseExperiment):
    experiment_id = "7"
    title = "GPG Graph Coverage & Edge Distribution Statistics"
    requires_vlm = False

    def run(self) -> pd.DataFrame:
        self.log_banner()
        cfg = self.ctx.config
        cached = self.ctx.artifacts.get("exp7_coverage_cache", {})
        rows = []

        for ds in self.ctx.datasets:
            if ds.name in cached:
                cov_m = cached[ds.name]
            else:
                samples = ds.list_samples(limit=cfg.experiments.exp6_7_num_scan_images)
                graphs = [self.ctx.gpg.build_gpg(s.image_path) for s in tqdm(samples, desc=f"Exp7 ({ds.name})")]
                _, cov_m = compute_graph_accuracy_and_coverage(graphs, [s.references for s in samples])

            rows.append({
                "Dataset": ds.name,
                "Avg Nodes/Image": cov_m["Avg Nodes/Image"],
                "Avg Edges/Image": cov_m["Avg Edges/Image"],
                "Graph Density / Coverage": f"{cov_m['Graph Density / Coverage (%)']:.2f}%",
                "Topological Edges": f"{cov_m['Topological Edges (%)']:.2f}%",
                "Directional Edges": f"{cov_m['Directional Edges (%)']:.2f}%",
            })

        df = pd.DataFrame(rows)
        save_dataframe_report(df, cfg.project.tables_dir, "table7_graph_coverage", "Experiment 7: GPG Graph Coverage")
        print("\n[Table 7 - GPG Graph Coverage]\n" + df.to_markdown(index=False))
        return df
