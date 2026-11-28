"""Experiment 3 visualization: Deep Ablation (E1 -> E4) grouped bar chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from gpg_sgcd.visualization.style import apply_academic_theme


def plot_deep_ablation_bar(df_exp3: pd.DataFrame, save_path: Path) -> Path:
    apply_academic_theme()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=df_exp3, x="Dataset", y="CIDEr-D", hue="Phase", palette="viridis", ax=ax)
    ax.set_title("Deep Ablation Study: Impact of Geometric Relations (CIDEr-D)", fontsize=14, pad=12)
    ax.set_ylabel("CIDEr-D Score", fontweight="bold")
    ax.legend(title="Configuration", bbox_to_anchor=(1.02, 1), loc="upper left")
    for patch in ax.patches:
        h = patch.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.4f}",
                (patch.get_x() + patch.get_width() / 2.0, h),
                ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=8.5,
            )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path
