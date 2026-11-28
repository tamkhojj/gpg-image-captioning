"""Experiment 9 visualization: Publication-ready Qualitative Case Study cards."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from gpg_sgcd.evaluation.runner import QualitativeRecord
from gpg_sgcd.visualization.style import CASE_STUDY_COLORS


def render_case_study_card(record: QualitativeRecord, is_correct: bool, save_path: Path) -> Path:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 5), facecolor=CASE_STUDY_COLORS["left_bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.5], wspace=0)

    ax_img = fig.add_subplot(gs[0])
    ax_img.set_facecolor(CASE_STUDY_COLORS["left_bg"])
    ax_img.set_title(f"Image ({record.dataset})", fontsize=16, fontweight="bold", pad=15)
    try:
        ax_img.imshow(Image.open(record.img_path).convert("RGB"), extent=[0.05, 0.95, 0.0, 1.0], aspect="auto")
    except Exception:
        pass
    ax_img.set_xlim(0, 1)
    ax_img.set_ylim(0, 1)
    ax_img.axis("off")

    ax_txt = fig.add_subplot(gs[1])
    ax_txt.set_xlim(0, 1)
    ax_txt.set_ylim(0, 1)
    ax_txt.axis("off")
    ax_txt.add_patch(patches.Rectangle((0, 0.5), 1, 0.5, linewidth=0, facecolor=CASE_STUDY_COLORS["gt_bg"]))
    ax_txt.add_patch(patches.Rectangle((0, 0), 1, 0.5, linewidth=0, facecolor=CASE_STUDY_COLORS["pred_bg"]))

    ax_txt.text(0.03, 0.75, "Ground Truth", fontsize=15, fontweight="bold", ha="left", va="center")
    ax_txt.text(0.30, 0.75, textwrap.fill(str(record.ground_truth), width=45), fontsize=15, ha="left", va="center", linespacing=1.5, color="black")

    text_color = CASE_STUDY_COLORS["correct"] if is_correct else CASE_STUDY_COLORS["incorrect"]
    icon = "✔" if is_correct else "✘"
    ax_txt.text(0.03, 0.25, "GPG", fontsize=15, fontweight="bold", ha="left", va="center")
    ax_txt.text(0.30, 0.25, textwrap.fill(str(record.generated), width=45), fontsize=15, ha="left", va="center", linespacing=1.5, color=text_color)
    ax_txt.text(0.95, 0.25, icon, fontsize=24, fontweight="bold", ha="center", va="center", color=text_color)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor(), pad_inches=0)
    plt.close(fig)
    return save_path
