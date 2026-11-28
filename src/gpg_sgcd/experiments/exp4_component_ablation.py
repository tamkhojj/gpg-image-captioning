"""Experiment 4: Logit Intervention Component Ablation (Penalty vs. Boost)."""

from __future__ import annotations

import pandas as pd

from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report


class Exp4ComponentAblation(BaseExperiment):
    experiment_id = "4"
    title = "Component Ablation of Logit Intervention (Penalty vs. Boost)"
    requires_vlm = True

    def run(self) -> pd.DataFrame:
        self.log_banner()
        assert self.ctx.eval_engine is not None
        cfg = self.ctx.config
        rows = []

        for ds in self.ctx.datasets:
            for comp in cfg.experiments.exp4_configs:
                use_gpg = bool(comp.get("use_gpg", True))
                metrics, _, _, _ = self.ctx.eval_engine.run_cycle(
                    dataset=ds,
                    lambda_val=self.ctx.best_lambda if use_gpg else 0.0,
                    num_images=cfg.experiments.num_test_images,
                    desc=f"Exp4 {comp['name']} ({ds.name})",
                    use_penalty=bool(comp["use_penalty"]),
                    use_boost=bool(comp["use_boost"]),
                    num_beams=cfg.experiments.exp4_num_beams,
                )
                rows.append({
                    "Dataset": ds.name,
                    "Configuration": comp["name"],
                    "BLEU-4": metrics.get("BLEU-4", 0.0),
                    "ROUGE-L": metrics.get("ROUGE-L", 0.0),
                    "CIDEr-D": metrics.get("CIDEr-D", 0.0),
                })

        df = pd.DataFrame(rows)
        for ds_name in df["Dataset"].unique():
            sub_df = df[df["Dataset"] == ds_name].drop(columns=["Dataset"])
            save_dataframe_report(sub_df, cfg.project.tables_dir, f"table4_component_ablation_{ds_name.lower()}", f"Experiment 4 ({ds_name})")
            print(f"\n[Table 4 - {ds_name}]\n" + sub_df.to_markdown(index=False))
        return df
