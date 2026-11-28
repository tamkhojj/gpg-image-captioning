"""Experiment 1: Hyperparameter Sensitivity on Logit Intervention Weight (Lambda)."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from gpg_sgcd.evaluation.runner import QualitativeRecord
from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report


class Exp1HyperparameterSensitivity(BaseExperiment):
    experiment_id = "1"
    title = "Hyperparameter Sensitivity (Lambda Sweep)"
    requires_vlm = True

    def run(self) -> pd.DataFrame:
        self.log_banner()
        assert self.ctx.eval_engine is not None
        cfg = self.ctx.config
        rows = []
        best_cider = -1.0
        best_lambda = cfg.model.logit_intervention.default_lambda
        qual_by_lambda: Dict[float, List[QualitativeRecord]] = {}
        model_short = cfg.model.vlm.model_id.split("/")[-1]

        for ds in self.ctx.datasets:
            for lam in cfg.experiments.exp1_lambdas:
                is_base = (lam == 0.0)
                metrics, qual_records, _, _ = self.ctx.eval_engine.run_cycle(
                    dataset=ds,
                    lambda_val=lam,
                    num_images=cfg.experiments.num_test_images,
                    desc=f"Exp1 {'Baseline' if is_base else f'Lambda={lam}'} ({ds.name})",
                    use_penalty=not is_base,
                    use_boost=not is_base,
                    num_beams=cfg.experiments.exp1_num_beams,
                )
                rows.append({
                    "Dataset": ds.name,
                    "Phase": "Baseline" if is_base else "GPG Hyperparam",
                    "Model": model_short,
                    "Lambda": lam,
                    **metrics,
                })
                if not is_base:
                    qual_by_lambda.setdefault(lam, []).extend(qual_records)
                    if ds.name == self.ctx.datasets[0].name and metrics.get("CIDEr-D", 0.0) > best_cider:
                        best_cider = metrics.get("CIDEr-D", 0.0)
                        best_lambda = lam

        df = pd.DataFrame(rows)
        for ds_name in df["Dataset"].unique():
            sub_df = df[df["Dataset"] == ds_name].drop(columns=["Dataset"])
            save_dataframe_report(sub_df, cfg.project.tables_dir, f"table1_hyperparam_{ds_name.lower()}", f"Experiment 1 ({ds_name})")
            print(f"\n[Table 1 - {ds_name}]\n" + sub_df.to_markdown(index=False))

        self.ctx.best_lambda = best_lambda
        self.ctx.best_qualitative_records = qual_by_lambda.get(best_lambda, [])
        return df
