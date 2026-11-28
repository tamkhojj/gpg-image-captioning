"""Experiment 3: Deep Ablation (E1 -> E4) Layering Geometric Relations + Bar Chart."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report
from gpg_sgcd.visualization.ablation_plots import plot_deep_ablation_bar


class Exp3DeepAblation(BaseExperiment):
    experiment_id = "3"
    title = "Deep Ablation (E1 -> E4): Geometric Relation Layering"
    requires_vlm = True

    def run(self) -> pd.DataFrame:
        self.log_banner()
        assert self.ctx.eval_engine is not None
        cfg = self.ctx.config
        rows = []

        for ds in self.ctx.datasets:
            for item in cfg.experiments.exp3_modes:
                use_gpg = bool(item.get("use_gpg", True))
                metrics, _, _, _ = self.ctx.eval_engine.run_cycle(
                    dataset=ds,
                    lambda_val=self.ctx.best_lambda if use_gpg else 0.0,
                    num_images=cfg.experiments.num_test_images,
                    desc=f"Exp3 {item['phase']} ({ds.name})",
                    use_penalty=use_gpg,
                    use_boost=use_gpg,
                    num_beams=cfg.experiments.exp3_num_beams,
                    edge_filter_mode=item["mode"],
                )
                rows.append({"Dataset": ds.name, "Phase": item["phase"], "Configuration": item["name"], **metrics})

        df = pd.DataFrame(rows)
        for ds_name in df["Dataset"].unique():
            sub_df = df[df["Dataset"] == ds_name].drop(columns=["Dataset", "Phase"])
            save_dataframe_report(sub_df, cfg.project.tables_dir, f"table3_deep_ablation_{ds_name.lower()}", f"Experiment 3 ({ds_name})")
            print(f"\n[Table 3 - {ds_name}]\n" + sub_df.to_markdown(index=False))

        if not df.empty:
            plot_deep_ablation_bar(df, save_path=Path(cfg.project.figures_dir) / "gpg_exp3_deep_ablation.png")
        return df
