"""Experiment 2: Decoding Strategy Comparison (Greedy vs. Beam Search k=3, k=5)."""

from __future__ import annotations

import pandas as pd

from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.utils.io_utils import save_dataframe_report


class Exp2DecodingStrategy(BaseExperiment):
    experiment_id = "2"
    title = "Decoding Strategy (Greedy vs. Beam Search)"
    requires_vlm = True

    def run(self) -> pd.DataFrame:
        self.log_banner()
        assert self.ctx.eval_engine is not None
        cfg = self.ctx.config
        rows = []

        for ds in self.ctx.datasets:
            for beam_cfg in cfg.experiments.exp2_beams_grid:
                name, k = beam_cfg["name"], int(beam_cfg["num_beams"])
                m_base, _, _, _ = self.ctx.eval_engine.run_cycle(
                    dataset=ds, lambda_val=0.0, num_images=cfg.experiments.num_test_images,
                    desc=f"Exp2 Base {name} ({ds.name})", use_penalty=False, use_boost=False, num_beams=k,
                )
                m_gpg, _, _, _ = self.ctx.eval_engine.run_cycle(
                    dataset=ds, lambda_val=self.ctx.best_lambda, num_images=cfg.experiments.num_test_images,
                    desc=f"Exp2 GPG {name} ({ds.name})", use_penalty=True, use_boost=True, num_beams=k,
                )
                rows.append({"Dataset": ds.name, "Strategy": name, "Method": "Baseline (No GPG)", "CIDEr-D": m_base.get("CIDEr-D", 0.0), "BLEU-4": m_base.get("BLEU-4", 0.0)})
                rows.append({"Dataset": ds.name, "Strategy": name, "Method": "GPG (Full)", "CIDEr-D": m_gpg.get("CIDEr-D", 0.0), "BLEU-4": m_gpg.get("BLEU-4", 0.0)})

        df = pd.DataFrame(rows)
        save_dataframe_report(df, cfg.project.tables_dir, "table2_decoding_strategy", "Experiment 2: Decoding Strategy")
        print("\n[Table 2 - Decoding Strategy]\n" + df.to_markdown(index=False))
        return df
