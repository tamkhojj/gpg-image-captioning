"""Experiment 5: Spatial Lexical Accuracy (Precision, Recall, F1-Score)."""

from __future__ import annotations

import pandas as pd

from gpg_sgcd.evaluation.spatial_metrics import compute_spatial_lexical_metrics
from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report


class Exp5SpatialLexicalAccuracy(BaseExperiment):
    experiment_id = "5"
    title = "Spatial Lexical Accuracy (Precision / Recall / F1)"
    requires_vlm = True

    def run(self) -> pd.DataFrame:
        self.log_banner()
        assert self.ctx.eval_engine is not None
        cfg = self.ctx.config
        vocab = cfg.vocabularies.spatial_eval_vocab
        rows = []

        for ds in self.ctx.datasets:
            _, _, hyp_base, ref_base = self.ctx.eval_engine.run_cycle(
                dataset=ds, lambda_val=0.0, num_images=cfg.experiments.num_test_images,
                desc=f"Exp5 Base ({ds.name})", use_penalty=False, use_boost=False, num_beams=cfg.experiments.exp5_num_beams,
            )
            _, _, hyp_gpg, ref_gpg = self.ctx.eval_engine.run_cycle(
                dataset=ds, lambda_val=self.ctx.best_lambda, num_images=cfg.experiments.num_test_images,
                desc=f"Exp5 GPG ({ds.name})", use_penalty=True, use_boost=True, num_beams=cfg.experiments.exp5_num_beams,
            )
            m_base = compute_spatial_lexical_metrics(hyp_base, ref_base, spatial_vocab=vocab)
            m_gpg = compute_spatial_lexical_metrics(hyp_gpg, ref_gpg, spatial_vocab=vocab)

            for method, m in [("Baseline (No GPG)", m_base), ("GPG (Ours)", m_gpg)]:
                rows.append({
                    "Dataset": ds.name,
                    "Method": method,
                    "Spatial Precision": f"{m['Spatial Precision']:.2f}%",
                    "Spatial Recall": f"{m['Spatial Recall']:.2f}%",
                    "Spatial F1-Score": f"{m['Spatial F1-Score']:.2f}%",
                })

        df = pd.DataFrame(rows)
        for ds_name in df["Dataset"].unique():
            sub_df = df[df["Dataset"] == ds_name].drop(columns=["Dataset"])
            save_dataframe_report(sub_df, cfg.project.tables_dir, f"table5_spatial_accuracy_{ds_name.lower()}", f"Experiment 5 ({ds_name})")
            print(f"\n[Table 5 - {ds_name}]\n" + sub_df.to_markdown(index=False))
        return df
