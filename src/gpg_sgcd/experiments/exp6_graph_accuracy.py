"""Experiment 6: Structural Accuracy of Extracted GPG (Node & Edge Accuracy)."""

from __future__ import annotations

import pandas as pd
from tqdm import tqdm

from gpg_sgcd.evaluation.graph_metrics import compute_graph_accuracy_and_coverage
from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report


class Exp6GraphAccuracy(BaseExperiment):
    experiment_id = "6"
    title = "GPG Structural Accuracy (Node & Edge Accuracy)"
    requires_vlm = False

    def run(self) -> pd.DataFrame:
        self.log_banner()
        cfg = self.ctx.config
        acc_rows, cov_cache = [], {}

        for ds in self.ctx.datasets:
            samples = ds.list_samples(limit=cfg.experiments.exp6_7_num_scan_images)
            graphs = [self.ctx.gpg.build_gpg(s.image_path) for s in tqdm(samples, desc=f"Exp6 ({ds.name})")]
            refs = [s.references for s in samples]
            acc_m, cov_m = compute_graph_accuracy_and_coverage(graphs, refs)
            cov_cache[ds.name] = cov_m
            acc_rows.append({
                "Dataset": ds.name,
                "Method": "GPG Extraction (Ours)",
                "GPG Node Accuracy": f"{acc_m['GPG Node Accuracy (%)']:.2f}%",
                "GPG Edge Accuracy": f"{acc_m['GPG Edge Accuracy (%)']:.2f}%",
            })

        self.ctx.artifacts["exp7_coverage_cache"] = cov_cache
        df = pd.DataFrame(acc_rows)
        save_dataframe_report(df, cfg.project.tables_dir, "table6_graph_accuracy", "Experiment 6: GPG Structural Accuracy")
        print("\n[Table 6 - GPG Structural Accuracy]\n" + df.to_markdown(index=False))
        return df
