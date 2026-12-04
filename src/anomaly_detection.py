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

The baseline features are not seasonally adjusted, so its flags are mostly
seasonal peaks and troughs (June, February). `seasonally_adjusted_anomalies`
repeats the detection after removing each district's usual level and each
calendar month's usual level, so it finds months that are unusual *for that
district at that time of year*. The two views answer different questions and
are both kept.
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


# --------------------------------------------------------------------------
# Seasonally adjusted detection
# --------------------------------------------------------------------------
SA_LOG_COLS = ("Total_Tourists", "Accidents")   # counts: adjust on the log scale


def seasonally_adjust(features: pd.DataFrame,
                      cols: list[str] = config.CLUSTER_FEATURES) -> pd.DataFrame:
    """Remove the district effect and the calendar-month effect from each feature.

    For every feature x (log1p for counts), the adjusted value is
    x - district mean - calendar-month mean + overall mean, i.e. the residual
    of an additive two-way (district + month) model. What remains is how far a
    district-month sits from what its district and its season would predict.
    """
    X = features[cols].astype(float).copy()
    for c in SA_LOG_COLS:
        if c in X:
            X[c] = np.log1p(X[c])
    return (X - X.groupby(features["district"]).transform("mean")
              - X.groupby(features["month"]).transform("mean") + X.mean())


def seasonally_adjusted_anomalies(features: pd.DataFrame,
                                  contamination: float = config.ISOLATION_CONTAMINATION,
                                  threshold: float = config.ANOMALY_STABLE_THRESHOLD,
                                  random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Isolation Forest, seed stability and second-opinion detectors on the
    seasonally adjusted features, with the same High / Medium / Low tiers as
    `confidence_table`.

    Returns a DataFrame aligned with `features`, with columns:

    * ``SA_Anomaly``      - baseline-seed Isolation-Forest flag
    * ``SA_IF_Flag_Freq`` - share of seeds that flag the cell
    * ``SA_LOF_Flag``, ``SA_MCD_Flag`` - second-opinion detectors
    * ``SA_Confidence``   - High / Medium / Low / ""
    * ``SA_Pattern``      - "Recurring" if the same district and calendar
      month is also flagged in the other year (more likely a district-specific
      seasonal pattern than a one-off event), otherwise "One-off"
    """
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(seasonally_adjust(features))
    base = IsolationForest(contamination=contamination, random_state=random_state,
                           n_estimators=300).fit_predict(X) == -1
    freq = isolation_stability(X, contaminations=(contamination,))["freqs"][contamination]
    second = second_opinion_detectors(X, contamination, random_state)

    out = pd.DataFrame(index=features.index)
    out["SA_Anomaly"] = base.astype(int)
    out["SA_IF_Flag_Freq"] = np.round(freq, 2)
    out["SA_LOF_Flag"] = second["LOF_Flag"].values
    out["SA_MCD_Flag"] = second["MCD_Flag"].values
    stable = freq >= threshold
    other = (out["SA_LOF_Flag"] == 1) | (out["SA_MCD_Flag"] == 1)
    out["SA_Confidence"] = np.where(stable & other, "High",
                           np.where(stable, "Medium",
                           np.where(base, "Low", "")))
    flagged = out["SA_Confidence"] != ""
    key = features["district"].astype(str) + "|" + features["month"].astype(str)
    repeats = key[flagged].value_counts()
    out["SA_Pattern"] = np.where(flagged, np.where(key.map(repeats).fillna(0) > 1,
                                                   "Recurring", "One-off"), "")
    return out


def compare_raw_and_adjusted(features: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side summary of the raw and seasonally adjusted flag sets."""
    peak = features["month"].isin([2, 6])
    rows = []
    for name, flag, tier in [("Raw features", "Anomaly", "Anomaly_Confidence"),
                             ("Seasonally adjusted", "SA_Anomaly", "SA_Confidence")]:
        f = features[flag] == 1
        t = features[tier]
        rows.append({
            "View": name,
            "Flags (5%)": int(f.sum()),
            "High confidence": int((t == "High").sum()),
            "Share of flags in Feb or Jun (%)": round(100 * float(peak[f].mean()), 1),
            "Distinct calendar months flagged": int(features.loc[f, "month"].nunique()),
        })
    both = int(((features["Anomaly"] == 1) & (features["SA_Anomaly"] == 1)).sum())
    out = pd.DataFrame(rows)
    out["Flagged by both views"] = both
    return out
