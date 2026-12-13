"""Build Tableau-ready CSVs for the Himachal tourism dashboard.

Usage (from the repository root, after running the pipeline):
    python dashboard/prepare_tableau_data.py

Reads
    data/raw/himachal_tourism_100k.csv                  daily totals and district centroids
    data/processed/clustered_dataset.csv                district-month panel (segments, anomalies)
    data/processed/anomaly_confidence.csv               confidence of the 15 anomaly flags
    data/processed/forecast_results.csv                 hold-out forecast with 95% intervals
    data/processed/forecast_cv_summary.csv              rolling-origin CV comparison
    data/processed/forecast_holdout_comparison.csv      hold-out comparison

Writes (dashboard/data/)
    district_month.csv       one row per district per month (288)
    district_summary.csv     one row per district (12)
    daily_demand.csv         one row per day: actual tourists, plus forecast on the hold-out
    forecast_models.csv      model comparison: hold-out and cross-validation errors

The dataset is simulated (see data/data_dictionary.md); every output inherits that.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "himachal_tourism_100k.csv"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "dashboard" / "data"

SEGMENT_ORDER = {
    "High-pressure tourism hotspot": 1,
    "Elevated-accident corridor": 2,
    "Low-volume / low-strain zone": 3,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW, parse_dates=["timestamp"])
    panel = pd.read_csv(PROC / "clustered_dataset.csv")
    conf = pd.read_csv(PROC / "anomaly_confidence.csv")

    centroids = (raw.groupby("district")[["latitude", "longitude"]].mean().round(4)
                 .reset_index())

    # ---- district_month ---------------------------------------------------------
    # the panel already carries Anomaly_Confidence; check it agrees with the standalone file
    flagged = panel.loc[panel["Anomaly"] == 1, ["district", "Period", "Anomaly_Confidence"]]
    assert (flagged.merge(conf, on=["district", "Period"], suffixes=("", "_c"))
            .eval("Anomaly_Confidence == Anomaly_Confidence_c").all()) and len(flagged) == len(conf)
    dm = panel.merge(centroids, on="district", how="left")
    district_month = pd.DataFrame({
        "district": dm["district"],
        "month_start": pd.to_datetime(dm["Period"] + "-01").dt.strftime("%Y-%m-%d"),
        "year": dm["year"],
        "month": dm["month"],
        "month_name": pd.to_datetime(dm["Period"] + "-01").dt.strftime("%b"),
        "trip_records": dm["Trip_Records"],
        "total_tourists": dm["Total_Tourists"],
        "avg_congestion": dm["Avg_Congestion"].round(2),
        "avg_safety_risk": dm["Avg_Safety_Risk"].round(3),
        "accidents": dm["Accidents"],
        "accident_rate_per_1k_trips": dm["Accident_Rate_per1k"].round(2),
        "bad_weather_share": dm["Bad_Weather_Share"].round(3),
        "infrastructure_index": dm["Infrastructure_Index"],
        "tourist_pressure_index": dm["Tourist_Pressure_Index"],
        "segment": dm["Cluster_Label"],
        "segment_order": dm["Cluster_Label"].map(SEGMENT_ORDER),
        "is_anomaly": dm["Anomaly"].astype(int),
        "anomaly_confidence": dm["Anomaly_Confidence"].fillna("Not flagged"),
        "latitude": dm["latitude"],
        "longitude": dm["longitude"],
    })
    assert len(district_month) == 288 and district_month["segment_order"].notna().all()

    # ---- district_summary -------------------------------------------------------
    g = district_month.groupby("district")
    summary = pd.DataFrame({
        "trip_records": g["trip_records"].sum(),
        "total_tourists": g["total_tourists"].sum(),
        "accidents": g["accidents"].sum(),
        "avg_congestion": g["avg_congestion"].mean().round(2),
        "anomaly_months": g["is_anomaly"].sum(),
        "months_as_hotspot": g["segment"].apply(lambda s: (s == "High-pressure tourism hotspot").sum()),
        "months_as_accident_corridor": g["segment"].apply(lambda s: (s == "Elevated-accident corridor").sum()),
    }).reset_index()
    summary["accident_rate_per_1k_trips"] = (1000 * summary["accidents"]
                                             / summary["trip_records"]).round(2)
    summary["main_segment"] = g["segment"].agg(lambda s: s.value_counts().idxmax()).values
    summary = summary.merge(centroids, on="district")

    # ---- daily_demand -----------------------------------------------------------
    daily = raw.groupby(raw["timestamp"].dt.normalize())["tourist_count"].sum()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full)  # days with no records stay empty (not interpolated)
    fc = pd.read_csv(PROC / "forecast_results.csv", parse_dates=["date"]).set_index("date")
    dd = pd.DataFrame({"date": full, "actual_tourists": daily.values})
    dd = dd.merge(fc[["forecast", "lower_95", "upper_95"]], left_on="date",
                  right_index=True, how="left")
    dd["period"] = dd["forecast"].notna().map({True: "Hold-out (forecast)", False: "History"})
    # forecast file and raw totals must agree on the hold-out actuals
    check = fc["actual"].dropna()
    assert (dd.set_index("date").loc[check.index, "actual_tourists"].values
            == check.values).all()
    dd["date"] = dd["date"].dt.strftime("%Y-%m-%d")

    # ---- forecast_models --------------------------------------------------------
    cv = pd.read_csv(PROC / "forecast_cv_summary.csv")
    ho = pd.read_csv(PROC / "forecast_holdout_comparison.csv").rename(columns={"Unnamed: 0": "model"})
    models = cv[["model", "MAE", "MAPE (%)"]].rename(
        columns={"MAE": "cv_mae", "MAPE (%)": "cv_mape_pct"}).merge(
        ho[["model", "MAE", "MAPE (%)"]].rename(
            columns={"MAE": "holdout_mae", "MAPE (%)": "holdout_mape_pct"}),
        on="model", how="outer")

    district_month.to_csv(OUT / "district_month.csv", index=False)
    summary.to_csv(OUT / "district_summary.csv", index=False)
    dd.to_csv(OUT / "daily_demand.csv", index=False)
    models.to_csv(OUT / "forecast_models.csv", index=False)

    print(f"district_month: {len(district_month)} rows | district_summary: {len(summary)} | "
          f"daily_demand: {len(dd)} ({dd['actual_tourists'].isna().sum()} days with no records) | "
          f"forecast_models: {len(models)}")
    print(f"tourists {district_month['total_tourists'].sum():,} | trips "
          f"{district_month['trip_records'].sum():,} | accidents {district_month['accidents'].sum()} | "
          f"anomalies {district_month['is_anomaly'].sum()}")
    print(summary.sort_values("total_tourists", ascending=False).to_string(index=False))
    print(models.to_string(index=False))


if __name__ == "__main__":
    main()
