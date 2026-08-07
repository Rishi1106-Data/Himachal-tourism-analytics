"""
anomaly_detection.py
=====================
Flags unusual district-months — combinations of demand, congestion, and
accidents that deviate from the bulk of the data and warrant operational
review (e.g. a safety audit or a capacity surge).

Uses Isolation Forest on the same standardised feature block as the
clustering step, so the two views (cluster segment + anomaly flag) are
directly comparable on the PCA map.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt

set_style()


def detect_anomalies(features: pd.DataFrame, X_scaled: np.ndarray,
                      contamination: float = config.ISOLATION_CONTAMINATION,
                      random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Fit Isolation Forest and attach anomaly flag/score columns to `features`.

    `Isolation_Raw` is the raw decision-function score; lower means more
    anomalous. `Anomaly` is a binary flag (1 = anomalous).
    """
    iso = IsolationForest(contamination=contamination, random_state=random_state,
                           n_estimators=300)
    features = features.copy()
    features["Anomaly_Score"] = iso.fit_predict(X_scaled)   # +1 normal, -1 anomaly
    features["Anomaly"] = (features["Anomaly_Score"] == -1).astype(int)
    features["Isolation_Raw"] = iso.decision_function(X_scaled)
    return features, iso


def anomaly_summary(features: pd.DataFrame) -> pd.DataFrame:
    """Mean indicators for normal vs anomalous district-months, for a quick
    sanity check that flagged cells are genuinely extreme."""
    cmp = (features.groupby("Anomaly")[["Total_Tourists", "Accidents",
            "Avg_Congestion", "Avg_Safety_Risk", "Tourist_Pressure_Index"]]
           .mean().round(2))
    cmp.index = ["Normal (0)", "Anomaly (1)"]
    return cmp

def top_anomalies(features: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """The n most anomalous district-months, ranked by isolation score."""
    cols = ["district", "Period", "Total_Tourists", "Accidents",
            "Avg_Congestion", "Tourist_Pressure_Index", "Isolation_Raw"]
    return (features.loc[features["Anomaly"] == 1, cols]
            .sort_values("Isolation_Raw").head(n))


def plot_anomalies_on_pca(pcs: np.ndarray, features: pd.DataFrame, evr: np.ndarray):
    """Overlay Isolation-Forest anomalies on the existing 2-D PCA projection."""
    fig = plt.figure(figsize=(10, 7))
    normal = features["Anomaly"].values == 0
    plt.scatter(pcs[normal, 0], pcs[normal, 1], c="#95a5a6", s=35, label="Normal", alpha=0.6)
    plt.scatter(pcs[~normal, 0], pcs[~normal, 1], c="#e74c3c", s=70, marker="D",
                edgecolor="k", label="Anomaly")
    plt.title("Isolation-Forest Anomalies on the PCA Map")
    plt.xlabel(f"PC1 ({evr[0]*100:.1f}%)"); plt.ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    plt.legend(); plt.tight_layout()
    save_fig(fig, "anomaly_pca")
    return fig
