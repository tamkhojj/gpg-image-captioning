"""Experiment 9: Qualitative Case Studies (Correct & Incorrect outputs vs. Ground Truth)."""

from __future__ import annotations

from pathlib import Path
from typing import List

from gpg_sgcd.experiments.base import BaseExperiment
from gpg_sgcd.visualization.case_study_ui import render_case_study_card


class Exp9CaseStudies(BaseExperiment):
    experiment_id = "9"
    title = "Qualitative Case Studies (Correct vs. Incorrect)"
    requires_vlm = True

    def run(self) -> List[str]:
        self.log_banner()
        cfg = self.ctx.config
        records = list(self.ctx.best_qualitative_records)

        if not records:
            assert self.ctx.eval_engine is not None
            for ds in self.ctx.datasets:
                _, ds_records, _, _ = self.ctx.eval_engine.run_cycle(
                    dataset=ds, lambda_val=self.ctx.best_lambda, num_images=cfg.experiments.num_test_images,
                    desc=f"Exp9 Pass ({ds.name})", use_penalty=True, use_boost=True, num_beams=cfg.experiments.default_num_beams,
                )
                records.extend(ds_records)

        saved_files: List[str] = []
        by_dataset = {}
        for rec in records:
            by_dataset.setdefault(rec.dataset, []).append(rec)

        idx = 0
        for ds_name, ds_recs in by_dataset.items():
            ordered = sorted(ds_recs, key=lambda r: r.score)
            if not ordered:
                continue
            for is_correct, rec in [(True, ordered[-1]), (False, ordered[0])]:
                tag = "correct" if is_correct else "incorrect"
                out_file = Path(cfg.project.figures_dir) / f"gpg_exp9_case_{ds_name}_{tag}_{idx}.png"
                render_case_study_card(record=rec, is_correct=is_correct, save_path=out_file)
                saved_files.append(str(out_file))
                idx += 1

        return saved_files
