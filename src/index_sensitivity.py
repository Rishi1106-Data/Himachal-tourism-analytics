"""
index_sensitivity.py
=====================
Stress-tests the two fixed-weight composite indices (`Infrastructure_Index`
and `Tourist_Pressure_Index`).

The weights in those indices are judgement calls, not fitted values. This
module asks two questions that need no outside data:

1. **Do the conclusions depend on the exact weights?**  Every weight is
   perturbed by up to +/-20% (one at a time, and jointly by Monte Carlo) and
   the district rankings are compared with the baseline.
2. **Does a data-driven weighting agree?**  The first principal component of
   each index's components is compared with the fixed-weight index.

What this can and cannot show: stability to the weights shows the ranking is
driven by the *components*, not by the arbitrary weighting. It does **not**
validate the indices against official records - that still needs external data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import config, feature_engineering
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt

set_style()

INDEX_WEIGHTS = {"Infrastructure": config.INFRA_WEIGHTS, "Pressure": config.PRESSURE_WEIGHTS}


def _score(components: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    """Weighted index, weights renormalised to sum to 1 (index stays on 0-100)."""
    w = np.asarray(weights, float)
    return 100 * (components.values @ (w / w.sum()))


def _district_mean(score: np.ndarray, districts: pd.Series) -> pd.Series:
    return pd.Series(score, index=districts.values).groupby(level=0).mean()


def effective_weights(panel: pd.DataFrame) -> pd.DataFrame:
    """Nominal weight vs *effective* influence of every component.

    A component's real influence on the ranking is roughly weight x spread
    (standard deviation across the panel). A component that barely varies
    contributes almost nothing whatever its nominal weight.
    """
    rows = []
    for name, comp in feature_engineering.index_components(panel).items():
        w = pd.Series(INDEX_WEIGHTS[name])
        sd = comp.std()
        eff = (w * sd) / (w * sd).sum()
        for c in comp.columns:
            rows.append({"Index": name, "Component": c, "Nominal weight": w[c],
                         "Std dev (0-1 scale)": round(sd[c], 3),
                         "Effective share": round(eff[c], 3)})
    return pd.DataFrame(rows)


def one_at_a_time(panel: pd.DataFrame, perturbation: float = config.SENSITIVITY_PERTURBATION):
    """Scale each weight by (1 -/+ perturbation) in turn, renormalise, and
    compare the district ranking with the baseline."""
    out = []
    for name, comp in feature_engineering.index_components(panel).items():
        base_w = np.array([INDEX_WEIGHTS[name][c] for c in comp.columns])
        base = _district_mean(_score(comp, base_w), panel["district"])
        for j, c in enumerate(comp.columns):
            for sign, label in ((1 - perturbation, "-"), (1 + perturbation, "+")):
                w = base_w.copy(); w[j] *= sign
                alt = _district_mean(_score(comp, w), panel["district"])
                out.append({
                    "Index": name, "Weight changed": f"{c} {label}{int(perturbation*100)}%",
                    "District Spearman rho": round(spearmanr(base, alt)[0], 3),
                    "Top-3 unchanged": set(base.nlargest(3).index) == set(alt.nlargest(3).index),
                    "Max rank shift": int((base.rank(ascending=False) - alt.rank(ascending=False)).abs().max()),
                })
    return pd.DataFrame(out)


def monte_carlo(panel: pd.DataFrame, perturbation: float = config.SENSITIVITY_PERTURBATION,
                n_draws: int = config.SENSITIVITY_DRAWS, seed: int = config.RANDOM_STATE):
    """Perturb all weights jointly, each by U(1 - p, 1 + p), many times.

    Returns (summary table, {index: per-district rank-range table}).
    """
    rng = np.random.default_rng(seed)
    summary, ranges = [], {}
    for name, comp in feature_engineering.index_components(panel).items():
        base_w = np.array([INDEX_WEIGHTS[name][c] for c in comp.columns])
        base_cell = _score(comp, base_w)
        base_d = _district_mean(base_cell, panel["district"])
        base_rank = base_d.rank(ascending=False)
        rho_cell, rho_d, top3, rank_draws = [], [], [], []
        for _ in range(n_draws):
            w = base_w * rng.uniform(1 - perturbation, 1 + perturbation, len(base_w))
            cell = _score(comp, w); d = _district_mean(cell, panel["district"])
            rho_cell.append(spearmanr(base_cell, cell)[0]); rho_d.append(spearmanr(base_d, d)[0])
            top3.append(len(set(base_d.nlargest(3).index) & set(d.nlargest(3).index)))
            rank_draws.append(d.rank(ascending=False).reindex(base_d.index).values)
        rank_draws = np.array(rank_draws)
        summary.append({
            "Index": name, "Draws": n_draws,
            "Cell-level rho (min)": round(min(rho_cell), 3), "Cell-level rho (mean)": round(np.mean(rho_cell), 3),
            "District rho (min)": round(min(rho_d), 3), "District rho (mean)": round(np.mean(rho_d), 3),
            "Top-3 districts kept (mean of 3)": round(np.mean(top3), 2),
            "Draws with identical top-3 (%)": round(100 * np.mean(np.array(top3) == 3), 1),
            "Largest rank range (places)": int((rank_draws.max(0) - rank_draws.min(0)).max()),
        })
        ranges[name] = (pd.DataFrame({"Baseline rank": base_rank.astype(int).values,
                                      "Best rank": rank_draws.min(0).astype(int),
                                      "Worst rank": rank_draws.max(0).astype(int)},
                                     index=base_d.index).sort_values("Baseline rank"))
    return pd.DataFrame(summary), ranges


def pca_crosscheck(panel: pd.DataFrame) -> pd.DataFrame:
    """Compare each fixed-weight index with the first principal component of
    its own (standardised) components - a data-driven weighting."""
    rows = []
    for name, comp in feature_engineering.index_components(panel).items():
        base_w = np.array([INDEX_WEIGHTS[name][c] for c in comp.columns])
        base_cell = _score(comp, base_w)
        pca = PCA(n_components=1).fit(StandardScaler().fit_transform(comp))
        pc = pca.transform(StandardScaler().fit_transform(comp))[:, 0]
        if spearmanr(pc, base_cell)[0] < 0:   # PCA sign is arbitrary
            pc = -pc
        d_base = _district_mean(base_cell, panel["district"])
        d_pc = _district_mean(pc, panel["district"])
        load = pd.Series(np.abs(pca.components_[0]), index=comp.columns)
        rows.append({
            "Index": name, "PC1 variance explained (%)": round(100 * pca.explained_variance_ratio_[0], 1),
            "Cell-level Spearman rho": round(spearmanr(pc, base_cell)[0], 3),
            "District Spearman rho": round(spearmanr(d_pc, d_base)[0], 3),
            "District Kendall tau": round(kendalltau(d_pc, d_base)[0], 3),
            "Top-3 districts agree": set(d_base.nlargest(3).index) == set(d_pc.nlargest(3).index),
            "Largest PC1 loading": load.idxmax(),
        })
    return pd.DataFrame(rows)


def plot_rank_ranges(ranges: dict):
    """Best-to-worst district rank under +/-20% weight perturbation."""
    fig, axes = plt.subplots(1, len(ranges), figsize=(14, 6), sharex=True)
    for ax, (name, rr) in zip(np.atleast_1d(axes), ranges.items()):
        rr = rr.iloc[::-1]
        y = np.arange(len(rr))
        ax.hlines(y, rr["Best rank"], rr["Worst rank"], color="#e74c3c", lw=6, alpha=0.5,
                  label="Rank range, 2,000 weight draws")
        ax.scatter(rr["Baseline rank"], y, color="#2c3e50", zorder=3, s=45, label="Baseline rank")
        ax.set_yticks(y); ax.set_yticklabels(rr.index)
        ax.set_xlabel("District rank (1 = highest index)")
        ax.set_title(f"{'Tourist Pressure' if name == 'Pressure' else name} Index")
        ax.set_xticks(range(1, len(rr) + 1))
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"District ranking under +/-{int(config.SENSITIVITY_PERTURBATION*100)}% "
                 f"random weight changes", fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "index_weight_sensitivity")
    return fig
