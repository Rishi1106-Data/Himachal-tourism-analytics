"""
exploratory_analysis.py
========================
Descriptive and inferential analysis of demand, mobility, and safety
patterns across space, time, and vehicle mix — the visual and statistical
backbone of the EDA section of the notebook.

Each `plot_*` function returns the Matplotlib Figure it built (and saves
it to `images/` via `visualization.save_fig`) so it can be reused
independently of the notebook, e.g. from a script or a future dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt
import seaborn as sns

set_style()


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_monthly_demand(df_clean: pd.DataFrame):
    """Line chart of total tourist volume across the full monthly timeline."""
    monthly = (df_clean.groupby(["year", "month"])["tourist_count"].sum().reset_index())
    monthly["date"] = pd.to_datetime(dict(year=monthly.year, month=monthly.month, day=1))
    monthly = monthly.sort_values("date")

    fig = plt.figure(figsize=(13, 5))
    plt.plot(monthly["date"], monthly["tourist_count"], marker="o", color="#2c3e50",
              label="Monthly tourist volume")
    plt.fill_between(monthly["date"], monthly["tourist_count"], alpha=0.15, color="#2c3e50")
    plt.title("Monthly Tourist Demand Across Himachal Pradesh (2023-2024)")
    plt.xlabel("Month"); plt.ylabel("Total tourists"); plt.legend()
    plt.tight_layout()
    save_fig(fig, "tourist_flow")
    return fig


def plot_seasonality(df_clean: pd.DataFrame):
    """Bar chart of total tourists by calendar month (both years combined)."""
    seasonal = df_clean.groupby("month")["tourist_count"].sum().reindex(range(1, 13))
    fig = plt.figure(figsize=(11, 5))
    sns.barplot(x=config.MONTH_LABELS, y=seasonal.values, color="#e67e22")
    plt.title("Seasonality - Total Tourists by Calendar Month (2023-2024 combined)")
    plt.xlabel("Month"); plt.ylabel("Total tourists")
    peak = int(np.argmax(seasonal.values))
    plt.axvline(peak, color="#c0392b", linestyle="--", label=f"Peak: {config.MONTH_LABELS[peak]}")
    plt.legend(); plt.tight_layout()
    save_fig(fig, "seasonality")
    return fig, seasonal


def plot_top_districts(df_clean: pd.DataFrame):
    """Horizontal bar chart ranking districts by total tourist volume."""
    top_d = df_clean.groupby("district")["tourist_count"].sum().sort_values(ascending=False)
    fig = plt.figure(figsize=(11, 5))
    sns.barplot(x=top_d.values, y=top_d.index, hue=top_d.index, palette="viridis", legend=False)
    plt.title("Total Tourist Volume by District")
    plt.xlabel("Total tourists"); plt.ylabel("District")
    plt.tight_layout()
    save_fig(fig, "top_districts")
    return fig, top_d


def plot_accident_burden(df_clean: pd.DataFrame):
    """Horizontal bar chart of recorded accident rate per 1,000 trips, by district."""
    acc_d = (df_clean.groupby("district")
             .agg(accidents=("accident_flag", "sum"), trips=("accident_flag", "size")))
    acc_d["per_1k_trips"] = (1000 * acc_d["accidents"] / acc_d["trips"]).round(2)
    acc_d = acc_d.sort_values("per_1k_trips", ascending=False)
    fig = plt.figure(figsize=(11, 5))
    sns.barplot(x=acc_d["per_1k_trips"], y=acc_d.index, hue=acc_d.index, palette="rocket", legend=False)
    plt.title("Recorded Accident Rate by District (per 1,000 trip records)")
    plt.xlabel("Accidents per 1,000 trips"); plt.ylabel("District")
    plt.tight_layout()
    save_fig(fig, "heatmap")  # accident-burden view used as the README "heatmap" figure
    return fig, acc_d


def plot_vehicle_mix(df_clean: pd.DataFrame):
    """Pie chart of vehicle-type composition of tourist traffic."""
    vt = df_clean["vehicle_type"].value_counts()
    fig = plt.figure(figsize=(7, 7))
    plt.pie(vt.values, labels=vt.index, autopct="%1.1f%%", startangle=90,
            colors=sns.color_palette("pastel"), wedgeprops=dict(edgecolor="w"))
    plt.title("Vehicle-Type Composition of Tourist Traffic")
    plt.tight_layout()
    save_fig(fig, "vehicle_mix")
    return fig, vt


def plot_distribution_and_weather(df_clean: pd.DataFrame):
    """Two-panel figure: tourist-count distribution and speed vs weather."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.histplot(df_clean["tourist_count"], bins=30, kde=True, color="#16a085", ax=axes[0])
    axes[0].set_title("Distribution of Tourists per Vehicle Record")
    axes[0].set_xlabel("Tourists per record"); axes[0].set_ylabel("Frequency")

    order = df_clean.groupby("weather")["speed_kmph"].median().sort_values().index
    sns.boxplot(data=df_clean, x="weather", y="speed_kmph", order=order,
                hue="weather", palette="coolwarm", legend=False, ax=axes[1])
    axes[1].set_title("Vehicle Speed by Weather Condition")
    axes[1].set_xlabel("Weather"); axes[1].set_ylabel("Speed (km/h)")
    plt.tight_layout()
    save_fig(fig, "distribution_weather")
    return fig


def plot_correlation_matrix(features: pd.DataFrame):
    """Annotated heat-map of Pearson correlations among panel indicators."""
    corr = features[config.CORR_VARS].corr()
    fig = plt.figure(figsize=(12, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .8})
    plt.title("Correlation Matrix - Panel Indicators")
    plt.tight_layout()
    save_fig(fig, "correlation_matrix")
    return fig, corr


def top_correlations(corr: pd.DataFrame, n: int = 8) -> list[tuple[str, str, float]]:
    """Return the top-n strongest pairwise associations (by |r|), deduplicated."""
    c = corr.where(~np.eye(len(corr), dtype=bool)).abs().unstack().dropna().sort_values(ascending=False)
    c = c[~c.index.duplicated()]
    out = []
    for (a, b), _ in c.items():
        if a < b:
            out.append((a, b, float(corr.loc[a, b])))
        if len(out) == n:
            break
    return out


# --------------------------------------------------------------------------
# Hypothesis testing (alpha = 0.05)
# --------------------------------------------------------------------------
def _magnitude(value: float, cuts: tuple[float, float, float]) -> str:
    """Label an effect size with Cohen's conventional small/medium/large cut-offs."""
    v = abs(value)
    if v < cuts[0]:
        return "negligible"
    if v < cuts[1]:
        return "small"
    if v < cuts[2]:
        return "medium"
    return "large"


def _holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def _cluster_robust_p(df: pd.DataFrame, formula: str, terms: list[str],
                      logit: bool = False) -> float:
    """Joint Wald-test p-value for `terms`, with standard errors clustered by
    district-month. Trips in the same district and month share weather,
    traffic and calendar conditions, so they are not independent; clustering
    stops the 100k trips from overstating the evidence."""
    import statsmodels.formula.api as smf

    groups = pd.factorize(df["district"].astype(str) + "_" + df["year"].astype(str)
                          + "_" + df["month"].astype(str))[0]
    model = smf.logit(formula, df) if logit else smf.ols(formula, df)
    kw = {"disp": 0} if logit else {}
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups}, **kw)
    names = [n for n in fit.params.index if any(n.startswith(t) for t in terms)]
    R = np.zeros((len(names), len(fit.params)))
    for row, n in enumerate(names):
        R[row, list(fit.params.index).index(n)] = 1.0
    return float(fit.wald_test(R, scalar=True).pvalue)


def run_hypothesis_tests(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Four planning-relevant hypothesis tests at trip level (alpha = 0.05):

    * H1 (ANOVA)      - mean vehicle speed differs across road types
    * H2 (Welch t)    - tourist safety-risk differs weekend vs weekday
    * H3 (Chi-square) - accident occurrence is associated with weather
    * H4 (Pearson r)  - congestion correlates with tourist safety-risk

    Besides the classical statistic and p-value, each test reports:

    * an **effect size** (eta-squared, Cohen's d, Cramer's V, r) with a
      small/medium/large label - with 100k trips almost any difference is
      "significant", so the size of the effect is what matters;
    * a **cluster-robust p-value** from the equivalent regression with
      standard errors clustered by district-month, because trips in the same
      district-month are not independent;
    * **Holm-adjusted** p-values across the four tests, for both versions.

    A hypothesis is counted as supported only if it survives the Holm
    correction on the cluster-robust p-value.
    """
    df = df_clean.copy()
    rows = []

    # H1 - speed by road type --------------------------------------------------
    groups = [g["speed_kmph"].values for _, g in df.groupby("road_type")]
    F, p = stats.f_oneway(*groups)
    grand = df["speed_kmph"].mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((df["speed_kmph"] - grand) ** 2).sum()
    eta2 = ss_between / ss_total
    p_cl = _cluster_robust_p(df, "speed_kmph ~ C(road_type)", ["C(road_type)"])
    rows.append(["H1  ANOVA  speed ~ road_type", f"F={F:.1f}", p,
                 "eta-squared", eta2, _magnitude(eta2, (0.01, 0.06, 0.14)), p_cl, ""])

    # H2 - safety risk weekend vs weekday -------------------------------------
    wk = df.loc[df["weekend_flag"] == 1, "tourist_safety_risk"]
    wd = df.loc[df["weekend_flag"] == 0, "tourist_safety_risk"]
    t, p = stats.ttest_ind(wk, wd, equal_var=False)
    pooled = np.sqrt(((len(wk) - 1) * wk.var() + (len(wd) - 1) * wd.var())
                     / (len(wk) + len(wd) - 2))
    d = (wk.mean() - wd.mean()) / pooled
    p_cl = _cluster_robust_p(df, "tourist_safety_risk ~ weekend_flag", ["weekend_flag"])
    rows.append(["H2  Welch t  risk ~ weekend vs weekday", f"t={t:.2f}", p,
                 "Cohen's d", d, _magnitude(d, (0.2, 0.5, 0.8)), p_cl, ""])

    # H3 - accidents by weather -----------------------------------------------
    table = pd.crosstab(df["weather"], df["accident_flag"])
    chi, p, dof, expected = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    v = np.sqrt(chi / (n * (min(table.shape) - 1)))
    p_cl = _cluster_robust_p(df, "accident_flag ~ C(weather)", ["C(weather)"], logit=True)
    note = ""
    if expected.min() < 5:
        # Chi-square needs expected counts >= 5; merge the smallest weather
        # category into the next smallest and re-test as a sensitivity check.
        sizes = table.sum(axis=1).sort_values()
        small, into = sizes.index[0], sizes.index[1]
        merged = pd.crosstab(df["weather"].replace({small: into}), df["accident_flag"])
        chi_m, p_m, dof_m, exp_m = stats.chi2_contingency(merged)
        note = (f"Min expected count {expected.min():.1f} < 5 ({small}: {int(sizes.iloc[0])} trips). "
                f"Merging {small} into {into}: chi2={chi_m:.1f}, dof={dof_m}, p={p_m:.1e}, "
                f"min expected {exp_m.min():.1f}.")
    rows.append(["H3  chi2  accident ~ weather", f"chi2={chi:.1f}, dof={dof}", p,
                 "Cramer's V", v, _magnitude(v, (0.1, 0.3, 0.5)), p_cl, note])

    # H4 - congestion vs safety risk ------------------------------------------
    r, p = stats.pearsonr(df["congestion_index"], df["tourist_safety_risk"])
    p_cl = _cluster_robust_p(df, "tourist_safety_risk ~ congestion_index", ["congestion_index"])
    rows.append(["H4  Pearson  congestion ~ safety_risk", f"r={r:.3f}", p,
                 "Pearson r", r, _magnitude(r, (0.1, 0.3, 0.5)), p_cl, ""])

    out = pd.DataFrame(rows, columns=["Test", "Statistic", "p_value", "Effect size",
                                      "Effect value", "Magnitude",
                                      "p (cluster-robust)", "Note"])
    out["Significant (alpha=0.05)"] = out["p_value"] < config.ALPHA
    out["p (Holm)"] = _holm(out["p_value"])
    out["p (cluster-robust, Holm)"] = _holm(out["p (cluster-robust)"])
    out["Supported after corrections"] = out["p (cluster-robust, Holm)"] < config.ALPHA
    out["Effect value"] = out["Effect value"].round(4)
    return out[["Test", "Statistic", "p_value", "Significant (alpha=0.05)",
                "Effect size", "Effect value", "Magnitude", "p (Holm)",
                "p (cluster-robust)", "p (cluster-robust, Holm)",
                "Supported after corrections", "Note"]]
