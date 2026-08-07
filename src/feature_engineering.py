"""
feature_engineering.py
=======================
Aggregates trip-level records into a District x Year x Month analytical
panel and derives planning-relevant composite indicators.

The panel (rather than the raw 100k trip log) is the unit of analysis
for clustering, anomaly detection, and Random-Forest driver analysis
downstream, because tourism planning decisions are made at the
administrative-unit / time-period level, not the individual trip level.
"""

from __future__ import annotations

import pandas as pd

from . import config


def minmax(series: pd.Series) -> pd.Series:
    """Scale a series to [0, 1]; small epsilon guards against zero range."""
    rng = series.max() - series.min()
    return (series - series.min()) / (rng + 1e-9)


def build_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned trip-level rows into a District x Year x Month panel.

    Adds two transparent composite indices built only from observed
    signals (no unobserved or fabricated targets):

    * **Infrastructure_Index** — higher where GPS signal is strong,
      congestion is low, sensors report continuously, and terrain is
      less mountain-dominated.
    * **Tourist_Pressure_Index** — higher where tourist volume,
      congestion, and vehicle occupancy are jointly elevated.
    """
    keys = ["district", "year", "month"]
    g = df.groupby(keys)

    panel = g.agg(
        Trip_Records=("vehicle_id", "size"),
        Unique_Vehicles=("vehicle_id", "nunique"),
        Total_Tourists=("tourist_count", "sum"),
        Avg_Tourists=("tourist_count", "mean"),
        Avg_Speed=("speed_kmph", "mean"),
        Avg_Congestion=("congestion_index", "mean"),
        Avg_Safety_Risk=("tourist_safety_risk", "mean"),
        Max_Safety_Risk=("tourist_safety_risk", "max"),
        Accidents=("accident_flag", "sum"),
        Avg_Occupancy=("occupancy", "mean"),
        Avg_GPS=("gps_signal_strength", "mean"),
        Weekend_Share=("weekend_flag", "mean"),
        Holiday_Share=("holiday_flag", "mean"),
    ).reset_index()

    def share(col: str, test) -> "pd.Series":
        return g[col].apply(test).reset_index(name="_v")["_v"].values

    panel["Mountain_Share"] = share("road_type", lambda s: (s == "Mountain Road").mean())
    panel["Bad_Weather_Share"] = share("weather", lambda s: s.isin(config.BAD_WEATHER).mean())
    panel["Intermittent_Share"] = share("sensor_status", lambda s: (s == "Intermittent").mean())

    panel["Infrastructure_Index"] = (100 * (
        0.40 * minmax(panel["Avg_GPS"]) +
        0.25 * (1 - minmax(panel["Avg_Congestion"])) +
        0.20 * (1 - panel["Intermittent_Share"]) +
        0.15 * (1 - panel["Mountain_Share"])
    )).round(2)

    panel["Tourist_Pressure_Index"] = (100 * (
        0.50 * minmax(panel["Total_Tourists"]) +
        0.30 * minmax(panel["Avg_Congestion"]) +
        0.20 * minmax(panel["Avg_Occupancy"])
    )).round(2)

    panel["Accident_Rate_per1k"] = (1000 * panel["Accidents"] / panel["Trip_Records"]).round(3)
    panel["Period"] = panel["year"].astype(str) + "-" + panel["month"].astype(str).str.zfill(2)

    return panel


if __name__ == "__main__":
    cleaned_path = config.PROCESSED_DIR / "cleaned_dataset.csv"
    df_clean = pd.read_csv(cleaned_path, parse_dates=["timestamp"])
    panel = build_panel(df_clean)
    out_path = config.PROCESSED_DIR / "feature_panel.csv"
    panel.to_csv(out_path, index=False)
    print(f"Panel shape: {panel.shape} -> wrote {out_path}")
