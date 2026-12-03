"""
driver_analysis.py
===================
Goes beyond a single Random-Forest importance ranking when asking *what is
associated with accidents?*

The first-pass ranking (`hotspot_detection.accident_driver_importance`) has
three weaknesses, each addressed here:

1. **It is measured in-sample** and impurity importance is biased towards
   features with many distinct values.  ->  `oos_permutation_importance`
   scores each feature on *held-out districts* by how much shuffling it hurts.
2. **Correlated features share credit unpredictably.**  Several inputs
   (safety risk, speed, GPS strength, mountain share, bad-weather share) have
   |r| of 0.8-0.97.  ->  features are grouped into correlation blocks and
   each block is shuffled as one unit, and `shap_importance` shows the
   direction and size of each feature's contribution.
3. **A ranking cannot separate "congestion matters" from "congested places
   and months also differ in other ways".**  ->  `fixed_effects_models`
   re-estimates the congestion association after adding controls and
   district and calendar-month fixed effects, so only variation *within* a
   district and *within* a calendar month is used.

None of this turns an observational dataset into a causal one: unobserved
factors that vary within a district-month can still drive both congestion and
accidents.  The aim is to show how much of the headline association survives
progressively stricter comparisons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt

set_style()


def _rf(random_state: int = config.RANDOM_STATE) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)


# --------------------------------------------------------------------------
# Out-of-sample predictive power
# --------------------------------------------------------------------------
def out_of_sample_r2(features: pd.DataFrame, cols: list[str] = config.RF_FEATURES) -> pd.DataFrame:
    """R^2 of the Random Forest under random folds vs leave-districts-out folds.

    If the model only memorised district identity, the leave-districts-out
    score would collapse; a similar score means the signal transfers to
    districts the model has never seen.
    """
    X, y, g = features[cols], features["Accidents"], features["district"]
    rows = []
    for name, cv, groups in [
        ("Random 5-fold", KFold(5, shuffle=True, random_state=config.RANDOM_STATE), None),
        (f"Leave-districts-out ({config.DRIVER_CV_SPLITS}-fold)",
         GroupKFold(config.DRIVER_CV_SPLITS), g),
    ]:
        pred = cross_val_predict(_rf(), X, y, cv=cv, groups=groups)
        rows.append({"Validation": name, "R2": round(r2_score(y, pred), 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Correlated feature blocks
# --------------------------------------------------------------------------
def correlation_blocks(features: pd.DataFrame, cols: list[str] = config.RF_FEATURES,
                       threshold: float = config.CORRELATION_BLOCK_THRESHOLD) -> list[list[str]]:
    """Group features whose absolute correlation exceeds `threshold`
    (average-linkage hierarchical clustering on 1 - |r|)."""
    corr = features[cols].corr().abs().values
    dist = squareform(1 - corr, checks=False)
    labels = fcluster(linkage(dist, method="average"), t=1 - threshold, criterion="distance")
    blocks: dict[int, list[str]] = {}
    for col, lab in zip(cols, labels):
        blocks.setdefault(int(lab), []).append(col)
    return list(blocks.values())


def _block_label(block: list[str], features: pd.DataFrame) -> str:
    if len(block) == 1:
        return block[0]
    lead = max(block, key=lambda c: abs(features[c].corr(features["Accidents"])))
    return f"{lead} (+{len(block) - 1} correlated)"


# --------------------------------------------------------------------------
# Permutation importance on held-out districts
# --------------------------------------------------------------------------
def oos_permutation_importance(features: pd.DataFrame, cols: list[str] = config.RF_FEATURES,
                               blocks: list[list[str]] | None = None,
                               n_repeats: int = config.PERMUTATION_REPEATS,
                               seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Rise in held-out squared error when a feature (or correlation block) is shuffled.

    The model is trained on some districts and scored on districts it has not
    seen. `blocks=None` shuffles one feature at a time; passing blocks shuffles
    each block's columns *together* (same row permutation), which stops
    correlated features from masking one another.
    """
    rng = np.random.default_rng(seed)
    units = blocks if blocks is not None else [[c] for c in cols]
    labels = [_block_label(u, features) for u in units]
    X, y, g = features[cols].reset_index(drop=True), features["Accidents"].reset_index(drop=True), features["district"]
    per_fold = {lab: [] for lab in labels}
    base_mse = []
    for tr, te in GroupKFold(config.DRIVER_CV_SPLITS).split(X, y, g):
        model = _rf().fit(X.iloc[tr], y.iloc[tr])
        Xte, yte = X.iloc[te].copy(), y.iloc[te].values
        mse0 = float(np.mean((yte - model.predict(Xte)) ** 2)); base_mse.append(mse0)
        for unit, lab in zip(units, labels):
            deltas = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[unit] = Xte[unit].values[perm]
                deltas.append(float(np.mean((yte - model.predict(Xp)) ** 2)) - mse0)
            per_fold[lab].append(np.mean(deltas))
    out = pd.DataFrame({
        "Mean rise in held-out MSE": {k: np.mean(v) for k, v in per_fold.items()},
        "Std across folds": {k: np.std(v) for k, v in per_fold.items()},
        "Folds with a rise (%)": {k: 100 * np.mean(np.array(v) > 0) for k, v in per_fold.items()},
    })
    out["Rise as % of baseline MSE"] = 100 * out["Mean rise in held-out MSE"] / np.mean(base_mse)
    return out.sort_values("Mean rise in held-out MSE", ascending=False).round(3)


# --------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------
def shap_importance(features: pd.DataFrame, cols: list[str] = config.RF_FEATURES):
    """Mean |SHAP| per feature and the direction of its effect.

    `Direction` is the Spearman correlation between a feature's value and its
    SHAP contribution: positive means higher values push predicted accidents
    up. Returns (summary table, shap_values, X) so the summary plot can be drawn.
    """
    import shap  # imported here so the rest of the module works without it

    X = features[cols].reset_index(drop=True)
    model = _rf().fit(X, features["Accidents"])
    sv = shap.TreeExplainer(model).shap_values(X)
    table = pd.DataFrame({
        "Mean |SHAP| (accidents/month)": np.abs(sv).mean(axis=0),
        "Direction (rho of value vs SHAP)": [spearmanr(X[c], sv[:, i])[0] for i, c in enumerate(cols)],
    }, index=cols).sort_values("Mean |SHAP| (accidents/month)", ascending=False).round(3)
    return table, sv, X


def plot_shap_summary(sv: np.ndarray, X: pd.DataFrame):
    import shap

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X, show=False, plot_size=None)
    plt.title("SHAP: how each feature moves predicted accidents per district-month")
    plt.tight_layout()
    fig = plt.gcf()
    save_fig(fig, "accident_shap_summary")
    return fig


# --------------------------------------------------------------------------
# Fixed-effects count regression
# --------------------------------------------------------------------------
def fixed_effects_models(features: pd.DataFrame, covariates: list[str] = config.FE_COVARIATES):
    """Poisson regression of accident counts, with trips as the exposure.

    Models, each adding stricter control around `Avg_Congestion`:

    * M0  congestion only
    * M1  + weather, weekend and occupancy
    * M2  + district fixed effects (compares months *within* a district)
    * M3  + calendar-month fixed effects (also removes the shared seasonal cycle)
    * M4  M3 + safety risk and speed (likely *outcomes of* congestion and road
      conditions, not independent causes - shown as a sensitivity check)

    Predictors are standardised, so each incidence-rate ratio (IRR) is the
    change in the accident rate for a 1-standard-deviation rise. Standard errors
    are clustered by district; with only 12 districts they are approximate, so a
    heteroskedasticity-robust (HC1) p-value is also given.
    """
    z = features.copy()
    for c in covariates + ["Avg_Safety_Risk", "Avg_Speed"]:
        z[c] = (z[c] - z[c].mean()) / z[c].std()
    groups = pd.factorize(z["district"])[0]
    base = " + ".join(covariates)
    specs = {
        "M0 congestion only": "Accidents ~ Avg_Congestion",
        "M1 + weather, weekend, occupancy": f"Accidents ~ {base}",
        "M2 + district fixed effects": f"Accidents ~ {base} + C(district)",
        "M3 + district and month fixed effects": f"Accidents ~ {base} + C(district) + C(month)",
        "M4 M3 + safety risk and speed": f"Accidents ~ {base} + Avg_Safety_Risk + Avg_Speed + C(district) + C(month)",
    }
    rows, fits = [], {}
    for name, formula in specs.items():
        kw = dict(family=sm.families.Poisson(), offset=np.log(z["Trip_Records"]))
        m = smf.glm(formula, z, **kw).fit(cov_type="cluster", cov_kwds={"groups": groups})
        m_hc = smf.glm(formula, z, **kw).fit(cov_type="HC1")
        ci = np.exp(m.conf_int().loc["Avg_Congestion"])
        rows.append({"Model": name, "Congestion IRR per 1 SD": round(float(np.exp(m.params["Avg_Congestion"])), 3),
                     "95% CI low": round(float(ci[0]), 3), "95% CI high": round(float(ci[1]), 3),
                     "p (district-clustered)": round(float(m.pvalues["Avg_Congestion"]), 3),
                     "p (HC1)": round(float(m_hc.pvalues["Avg_Congestion"]), 3),
                     "Deviance / df": round(float(m.deviance / m.df_resid), 2)})
        fits[name] = m
    progression = pd.DataFrame(rows)

    m3 = fits["M3 + district and month fixed effects"]
    terms = [t for t in m3.params.index if not t.startswith(("C(", "Intercept"))]
    ci3 = np.exp(m3.conf_int().loc[terms])
    full = pd.DataFrame({"IRR per 1 SD": np.exp(m3.params[terms]), "95% CI low": ci3[0],
                         "95% CI high": ci3[1], "p (district-clustered)": m3.pvalues[terms]}).round(3)
    return progression, full


def plot_congestion_adjustment(progression: pd.DataFrame):
    """Forest plot: congestion IRR as controls are added."""
    d = progression.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(d))
    ax.errorbar(d["Congestion IRR per 1 SD"], y,
                xerr=[d["Congestion IRR per 1 SD"] - d["95% CI low"],
                      d["95% CI high"] - d["Congestion IRR per 1 SD"]],
                fmt="o", color="#2c3e50", ecolor="#7f8c8d", capsize=4, lw=1.6)
    ax.axvline(1, color="#e74c3c", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(d["Model"])
    ax.set_xlabel("Accident-rate ratio for +1 SD congestion  (1 = no association)")
    ax.set_title("Does the congestion-accident link survive stricter controls?")
    plt.tight_layout()
    save_fig(fig, "accident_congestion_adjustment")
    return fig
