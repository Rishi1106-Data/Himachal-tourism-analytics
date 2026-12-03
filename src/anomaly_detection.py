"""
anomaly_detection.py
=====================
Flags unusual district-months — combinations of demand, congestion, and
accidents that deviate from the bulk of the data and warrant operational
review (e.g. a safety audit or a capacity surge).

Uses Isolation Forest on the same standardised feature block as the
clustering step, so the two views (cluster segment + anomaly flag) are
directly comparable on the PCA map.

There is no verified incident register to score the flags against, so the
module also asks how *trustworthy* they are without one:

* **Stability** - is a cell still flagged when the Isolation Forest seed and
  the contamination level change? (`isolation_stability`)
* **Agreement** - do two differently-built detectors, Local Outlier Factor
  (local density) and a robust Mahalanobis distance (global, Gaussian-shaped),
  flag the same cells? (`second_opinion_detectors`)

`confidence_table` combines both into High / Medium / Low tiers. A flag
means "the data pattern is unusual", never "an incident occurred".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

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


# --------------------------------------------------------------------------
# Trustworthiness of the flags without a ground-truth incident register
# --------------------------------------------------------------------------
def isolation_stability(X_scaled: np.ndarray,
                        contaminations: tuple = config.ANOMALY_CONTAMINATIONS,
                        n_seeds: int = config.ANOMALY_N_SEEDS) -> dict:
    """Refit Isolation Forest over many seeds and contamination levels.

    Returns {contamination: array of flag frequencies (share of seeds that
    flagged each cell)}, plus a run-to-run agreement table.
    """
    freqs, agreement = {}, []
    for c in contaminations:
        runs = np.array([
            IsolationForest(contamination=c, random_state=seed, n_estimators=300)
            .fit_predict(X_scaled) == -1 for seed in range(n_seeds)])
        freqs[c] = runs.mean(axis=0)
        jac = [(runs[i] & runs[j]).sum() / (runs[i] | runs[j]).sum()
               for i in range(n_seeds) for j in range(i + 1, n_seeds)]
        agreement.append({
            "Contamination": c, "Flags per run": round(runs.sum(axis=1).mean(), 1),
            "Cells ever flagged": int((freqs[c] > 0).sum()),
            f"Flagged in >= {int(config.ANOMALY_STABLE_THRESHOLD*100)}% of seeds":
                int((freqs[c] >= config.ANOMALY_STABLE_THRESHOLD).sum()),
            "Flagged in every seed": int((freqs[c] == 1).sum()),
            "Mean pairwise Jaccard between seeds": round(float(np.mean(jac)), 3),
        })
    return {"freqs": freqs, "agreement": pd.DataFrame(agreement)}


def second_opinion_detectors(X_scaled: np.ndarray,
                             contamination: float = config.ISOLATION_CONTAMINATION,
                             random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Two independent detectors, each flagging the same share of cells as the
    Isolation Forest so the comparison is like-for-like.

    * LOF flags cells in sparse *local* neighbourhoods.
    * Robust Mahalanobis (Minimum Covariance Determinant) flags cells far from
      the bulk in a *global*, elliptical sense.
    """
    lof = LocalOutlierFactor(n_neighbors=config.LOF_NEIGHBORS, contamination=contamination)
    lof_flag = lof.fit_predict(X_scaled) == -1
    d = MinCovDet(random_state=random_state).fit(X_scaled).mahalanobis(X_scaled)
    mcd_flag = d >= np.quantile(d, 1 - contamination)
    return pd.DataFrame({"LOF_Flag": lof_flag.astype(int), "MCD_Flag": mcd_flag.astype(int)})


def detector_overlap(features: pd.DataFrame, stable: np.ndarray) -> pd.DataFrame:
    """Pairwise Jaccard overlap between the detectors' flag sets."""
    sets = {"Isolation Forest (baseline seed)": features["Anomaly"].values.astype(bool),
            "Isolation Forest (stable)": stable.astype(bool),
            "Local Outlier Factor": features["LOF_Flag"].values.astype(bool),
            "Robust Mahalanobis (MCD)": features["MCD_Flag"].values.astype(bool)}
    rows = []
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter, union = (sets[a] & sets[b]).sum(), (sets[a] | sets[b]).sum()
            rows.append({"Detector A": a, "Detector B": b, "Both flag": int(inter),
                         "Jaccard overlap": round(inter / union, 2)})
    return pd.DataFrame(rows)


def confidence_table(features: pd.DataFrame, freq_main: np.ndarray,
                     threshold: float = config.ANOMALY_STABLE_THRESHOLD) -> pd.DataFrame:
    """Attach stability and agreement columns and a confidence tier.

    Tiers (for cells flagged by the baseline or any stable Isolation Forest):

    * **High**   - stable Isolation-Forest flag AND flagged by LOF or MCD.
    * **Medium** - stable Isolation-Forest flag only.
    * **Low**    - baseline flag that is seed-dependent (not stable).
    """
    out = features.copy()
    out["IF_Flag_Freq"] = np.round(freq_main, 2)
    out["Stable_Anomaly"] = (freq_main >= threshold).astype(int)
    other = ((out["LOF_Flag"] == 1) | (out["MCD_Flag"] == 1))
    tier = np.where((out["Stable_Anomaly"] == 1) & other, "High",
           np.where(out["Stable_Anomaly"] == 1, "Medium",
           np.where(out["Anomaly"] == 1, "Low", "")))
    out["Anomaly_Confidence"] = tier
    return out


def plot_anomaly_stability(features: pd.DataFrame):
    """Flag frequency across seeds for every cell ever flagged, coloured by tier."""
    d = features[features["IF_Flag_Freq"] > 0].copy()
    d["label"] = d["district"] + "  " + d["Period"]
    d = d.sort_values(["IF_Flag_Freq", "label"])
    colours = d["Anomaly_Confidence"].map({"High": "#c0392b", "Medium": "#e67e22",
                                           "Low": "#95a5a6", "": "#bdc3c7"})
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(d) + 2))
    ax.barh(d["label"], 100 * d["IF_Flag_Freq"], color=colours)
    ax.axvline(100 * config.ANOMALY_STABLE_THRESHOLD, color="k", ls="--", lw=1)
    ax.set_xlabel(f"% of {config.ANOMALY_N_SEEDS} Isolation-Forest seeds that flag the cell "
                  f"(contamination {config.ISOLATION_CONTAMINATION:.0%})")
    ax.set_title("How stable are the anomaly flags?")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#c0392b", "#e67e22", "#95a5a6", "#bdc3c7")]
    ax.legend(handles, ["High: stable + 2nd detector agrees", "Medium: stable only",
                        "Low: baseline flag, but seed-dependent",
                        "Not a baseline flag (flagged only by some seeds)"],
              loc="lower right", fontsize=8)
    plt.tight_layout()
    save_fig(fig, "anomaly_stability")
    return fig
