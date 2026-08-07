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
def run_hypothesis_tests(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Four planning-relevant hypothesis tests at trip level (alpha = 0.05):

    * H1 (ANOVA)      - mean vehicle speed differs across road types
    * H2 (Welch t)    - tourist safety-risk differs weekend vs weekday
    * H3 (Chi-square) - accident occurrence is associated with weather
    * H4 (Pearson r)  - congestion correlates with tourist safety-risk
    """
    results = []

    groups = [g["speed_kmph"].values for _, g in df_clean.groupby("road_type")]
    F, p = stats.f_oneway(*groups)
    results.append(["H1  ANOVA  speed ~ road_type", f"F={F:.1f}", p])

    wk = df_clean.loc[df_clean["weekend_flag"] == 1, "tourist_safety_risk"]
    wd = df_clean.loc[df_clean["weekend_flag"] == 0, "tourist_safety_risk"]
    t, p = stats.ttest_ind(wk, wd, equal_var=False)
    results.append(["H2  Welch t  risk ~ weekend vs weekday", f"t={t:.2f}", p])

    chi, p, dof, _ = stats.chi2_contingency(
        pd.crosstab(df_clean["weather"], df_clean["accident_flag"])
    )
    results.append(["H3  chi2  accident ~ weather", f"chi2={chi:.1f}, dof={dof}", p])

    r, p = stats.pearsonr(df_clean["congestion_index"], df_clean["tourist_safety_risk"])
    results.append(["H4  Pearson  congestion ~ safety_risk", f"r={r:.3f}", p])

    out = pd.DataFrame(results, columns=["Test", "Statistic", "p_value"])
    out["Significant (alpha=0.05)"] = out["p_value"] < config.ALPHA
    return out
