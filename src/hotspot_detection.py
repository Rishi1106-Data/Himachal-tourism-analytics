"""
hotspot_detection.py
=====================
Identifies tourism and safety "hotspots" — districts and district-months
that concentrate disproportionate tourist demand, congestion, or accident
risk — and ranks the observed drivers of accident counts.

This module deliberately works only from already-computed, observed
signals (district aggregates, cluster labels, Random-Forest importances).
It does not introduce a new predictive target.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt
import seaborn as sns

set_style()


def demand_hotspots(df_clean: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Top-N districts by total tourist volume — capacity/staffing hotspots."""
    return (df_clean.groupby("district")["tourist_count"].sum()
            .sort_values(ascending=False).head(top_n)
            .rename("total_tourists").reset_index())


def safety_hotspots(df_clean: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Top-N districts by accident rate per 1,000 trips — safety hotspots."""
    acc_d = (df_clean.groupby("district")
             .agg(accidents=("accident_flag", "sum"), trips=("accident_flag", "size")))
    acc_d["per_1k_trips"] = (1000 * acc_d["accidents"] / acc_d["trips"]).round(2)
    return acc_d.sort_values("per_1k_trips", ascending=False).head(top_n).reset_index()


def cluster_based_hotspots(features: pd.DataFrame) -> pd.DataFrame:
    """District-months already labelled by `clustering.py` as high-pressure
    or elevated-accident regimes — the panel-level view of a hotspot.
    """
    mask = features["Cluster_Label"].isin(
        ["High-pressure tourism hotspot", "Elevated-accident corridor"]
    )
    cols = ["district", "Period", "Cluster_Label", "Total_Tourists",
            "Accidents", "Tourist_Pressure_Index"]
    return features.loc[mask, cols].sort_values("Tourist_Pressure_Index", ascending=False)


def accident_driver_importance(features: pd.DataFrame,
                                rf_features: list[str] = config.RF_FEATURES,
                                random_state: int = config.RANDOM_STATE) -> pd.Series:
    """Random-Forest impurity-based feature importance for predicting
    `Accidents` per district-month — ranks the observed factors most
    associated with recorded accident counts, to prioritise interventions
    at the identified hotspots.

    This is the *first-pass*, in-sample ranking. It is impurity-based, so it
    favours features with many distinct values and splits credit unpredictably
    among correlated inputs, and it says nothing about direction or causation.
    `driver_analysis.py` re-examines it with out-of-district permutation
    importance, SHAP and fixed-effects regression.
    """
    rf = RandomForestRegressor(n_estimators=400, random_state=random_state, n_jobs=-1)
    rf.fit(features[rf_features], features["Accidents"])
    return pd.Series(rf.feature_importances_, index=rf_features).sort_values(ascending=False)


def plot_driver_importance(importance: pd.Series):
    fig = plt.figure(figsize=(11, 6))
    sns.barplot(x=importance.values, y=importance.index, hue=importance.index,
                palette="mako", legend=False)
    plt.title("Random-Forest Feature Importance for Road Accidents")
    plt.xlabel("Importance (impurity reduction)"); plt.ylabel("Feature")
    plt.tight_layout()
    save_fig(fig, "accident_driver_importance")
    return fig
