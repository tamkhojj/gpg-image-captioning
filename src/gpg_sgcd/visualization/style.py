"""Shared publication-grade Matplotlib/Seaborn styling and color palettes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

BOX_PALETTE = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#d35400"]
TOPO_EDGE_COLORS = {
    "inside": "#e74c3c",
    "containing": "#c0392b",
    "overlap": "#8e44ad",
    "disjoint": "#2c3e50",
}
CASE_STUDY_COLORS = {
    "left_bg": "#e8ecef",
    "gt_bg": "#f3f5e9",
    "pred_bg": "#e6f2ff",
    "correct": "#1e7b23",
    "incorrect": "#cc0000",
}


def apply_academic_theme() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "axes.titleweight": "bold"})
