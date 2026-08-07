"""
visualization.py
=================
Shared Matplotlib/Seaborn styling and figure-saving helpers used by every
other module in `src/`, so all figures in the notebook and README share a
consistent, publication-ready look.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from . import config


def set_style() -> None:
    """Apply the project-wide Seaborn theme and Matplotlib rcParams."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams.update(config.PLOT_STYLE)


def save_fig(fig: plt.Figure, name: str, images_dir: Path = config.IMAGES_DIR) -> Path:
    """Save a figure to `images/<name>.png` at 150 DPI with tight bounding box."""
    images_dir.mkdir(parents=True, exist_ok=True)
    out_path = images_dir / f"{name}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path
