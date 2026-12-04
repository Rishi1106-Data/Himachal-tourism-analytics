"""
pipeline.py
===========
End-to-end orchestration script that reproduces every artefact in
`data/processed/` and `images/` from the raw CSV in `data/raw/`, using
only the reusable functions defined in the other `src/` modules.

Run from the repository root:

    python -m src.pipeline

This is the same logic that appears narrated, with EDA commentary and
inline figures, in `notebooks/Himachal_Tourism_Analysis.ipynb` — the
notebook is for exploration and storytelling, this script is for
reproducible, testable execution.
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from . import (anomaly_detection, clustering, config, data_preprocessing,
               driver_analysis, exploratory_analysis, feature_engineering,
               forecasting, hotspot_detection, index_sensitivity)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> dict:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load, validate, clean --------------------------------------------------
    df_raw = data_preprocessing.load_dataset()
    data_preprocessing.validate_dataset(df_raw)
    df_clean = data_preprocessing.clean_data(df_raw)
    df_clean.to_csv(config.PROCESSED_DIR / "cleaned_dataset.csv", index=False)

    # 2. Feature engineering ------------------------------------------------------
    features = feature_engineering.build_panel(df_clean)

    # 3. EDA figures + hypothesis tests -------------------------------------------
    exploratory_analysis.plot_monthly_demand(df_clean)
    _, seasonal = exploratory_analysis.plot_seasonality(df_clean)
    _, top_d = exploratory_analysis.plot_top_districts(df_clean)
    _, acc_d = exploratory_analysis.plot_accident_burden(df_clean)
    exploratory_analysis.plot_vehicle_mix(df_clean)
    exploratory_analysis.plot_distribution_and_weather(df_clean)
    _, corr = exploratory_analysis.plot_correlation_matrix(features)
    hypothesis_results = exploratory_analysis.run_hypothesis_tests(df_clean)
    hypothesis_results.to_csv(config.PROCESSED_DIR / "hypothesis_test_results.csv", index=False)

    # 4. Clustering -----------------------------------------------------------------
    X_scaled, scaler = clustering.scale_features(features)
    kmeans, k_opt, inertias, sils = clustering.select_k_and_fit(X_scaled)
    features["Cluster"] = kmeans.labels_
    clustering.plot_k_selection(range(2, 9), inertias, sils, k_opt)
    cluster_validation = clustering.validate_clusters(X_scaled, features["Cluster"].values)
    profile, names = clustering.profile_and_label_clusters(features)
    clustering.plot_cluster_sizes(features)
    fig_pca, pca, evr = clustering.plot_pca_projection(X_scaled, kmeans, features["Cluster"].values)
    pcs = pca.transform(X_scaled)

    # 5. Hotspot detection ------------------------------------------------------------
    demand_hot = hotspot_detection.demand_hotspots(df_clean)
    safety_hot = hotspot_detection.safety_hotspots(df_clean)
    cluster_hot = hotspot_detection.cluster_based_hotspots(features)
    importance = hotspot_detection.accident_driver_importance(features)
    hotspot_detection.plot_driver_importance(importance)

    # 5b. Accident drivers, re-examined (out-of-district permutation, SHAP, fixed effects)
    oos_r2 = driver_analysis.out_of_sample_r2(features)
    blocks = driver_analysis.correlation_blocks(features)
    perm_single = driver_analysis.oos_permutation_importance(features)
    perm_blocks = driver_analysis.oos_permutation_importance(features, blocks=blocks)
    shap_table, shap_values, shap_X = driver_analysis.shap_importance(features)
    driver_analysis.plot_shap_summary(shap_values, shap_X)
    fe_progression, fe_full = driver_analysis.fixed_effects_models(features)
    driver_analysis.plot_congestion_adjustment(fe_progression)
    rank_cmp = pd.DataFrame({
        "Impurity (in-sample)": importance.rank(ascending=False),
        "Permutation (held-out districts)": perm_single["Mean rise in held-out MSE"].rank(ascending=False),
        "SHAP (mean |value|)": shap_table["Mean |SHAP| (accidents/month)"].rank(ascending=False),
    }).astype(int).sort_values("Impurity (in-sample)")
    fe_pooled = fe_progression.iloc[0]
    fe_strict = fe_progression.iloc[3]

    # 5c. Do the composite indices depend on their (judgement-call) weights?
    ix_effective = index_sensitivity.effective_weights(features)
    ix_oat = index_sensitivity.one_at_a_time(features)
    ix_mc, ix_ranges = index_sensitivity.monte_carlo(features)
    ix_pca = index_sensitivity.pca_crosscheck(features)
    index_sensitivity.plot_rank_ranges(ix_ranges)

    # 6. Anomaly detection -------------------------------------------------------------
    features, iso = anomaly_detection.detect_anomalies(features, X_scaled)
    anomaly_detection.plot_anomalies_on_pca(pcs, features, evr)
    anomaly_cmp = anomaly_detection.anomaly_summary(features)
    stability = anomaly_detection.isolation_stability(X_scaled)
    features = pd.concat([features, anomaly_detection.second_opinion_detectors(X_scaled)], axis=1)
    stable_mask = stability["freqs"][config.ISOLATION_CONTAMINATION] >= config.ANOMALY_STABLE_THRESHOLD
    detector_overlap = anomaly_detection.detector_overlap(features, stable_mask)
    features = anomaly_detection.confidence_table(
        features, stability["freqs"][config.ISOLATION_CONTAMINATION])
    anomaly_detection.plot_anomaly_stability(features)
    tiers = features["Anomaly_Confidence"].value_counts()
    # Seasonally adjusted view: unusual for that district at that time of year
    features = pd.concat([features, anomaly_detection.seasonally_adjusted_anomalies(features)], axis=1)
    sa_compare = anomaly_detection.compare_raw_and_adjusted(features)
    sa_tiers = features["SA_Confidence"].value_counts()

    # 7. Forecasting ---------------------------------------------------------------------
    daily, n_missing = forecasting.build_daily_series(df_clean)
    forecasting.plot_daily_series(daily)
    result = forecasting.forecast_and_evaluate(daily)
    forecasting.plot_forecast(result)
    forecasting.plot_model_comparison(result["cv_summary"])
    cv_summary = result["cv_summary"]
    seasonal_cv = cv_summary.loc[f"Fourier-SARIMAX (K={result['fourier_k']})"]
    old_cv = cv_summary.loc["ARIMA (AIC grid, previous model)"]
    snaive_cv = cv_summary.loc["Seasonal naive (364 d)"]

    # 8. Persist processed datasets --------------------------------------------------------
    features.to_csv(config.PROCESSED_DIR / "clustered_dataset.csv", index=False)
    features[features["Anomaly"] == 1].to_csv(config.PROCESSED_DIR / "anomaly_dataset.csv", index=False)

    forecast_df = pd.DataFrame({
        "date": result["test"].index,
        "actual": result["test"].values,
        "forecast": np.round(result["forecast_mean"].values, 1),
        "lower_95": np.round(result["conf_int"]["lower"].values, 1),
        "upper_95": np.round(result["conf_int"]["upper"].values, 1),
    })
    forecast_df.to_csv(config.PROCESSED_DIR / "forecast_results.csv", index=False)
    result["cv_summary"].to_csv(config.PROCESSED_DIR / "forecast_cv_summary.csv")
    result["cv_results"].to_csv(config.PROCESSED_DIR / "forecast_cv_folds.csv", index=False)
    result["holdout_comparison"].to_csv(config.PROCESSED_DIR / "forecast_holdout_comparison.csv")

    out = config.PROCESSED_DIR
    oos_r2.to_csv(out / "accident_oos_r2.csv", index=False)
    perm_single.to_csv(out / "accident_permutation_importance.csv")
    perm_blocks.to_csv(out / "accident_permutation_blocks.csv")
    shap_table.to_csv(out / "accident_shap_importance.csv")
    rank_cmp.to_csv(out / "accident_driver_rank_comparison.csv")
    fe_progression.to_csv(out / "accident_fixed_effects_progression.csv", index=False)
    fe_full.to_csv(out / "accident_fixed_effects_full_model.csv")
    stability["agreement"].to_csv(out / "anomaly_stability_summary.csv", index=False)
    detector_overlap.to_csv(out / "anomaly_detector_overlap.csv", index=False)
    features.loc[features["Anomaly_Confidence"] != "",
                 ["district", "Period", "Anomaly", "IF_Flag_Freq", "LOF_Flag", "MCD_Flag",
                  "Anomaly_Confidence"]].sort_values(["Anomaly_Confidence", "IF_Flag_Freq"],
                                                    ascending=[True, False]
                                                    ).to_csv(out / "anomaly_confidence.csv", index=False)
    tier_order = {"High": 0, "Medium": 1, "Low": 2}
    (features.loc[features["SA_Confidence"] != "",
                  ["district", "Period", "SA_Anomaly", "SA_IF_Flag_Freq", "SA_LOF_Flag",
                   "SA_MCD_Flag", "SA_Confidence", "SA_Pattern", "Anomaly"]]
     .sort_values(["SA_Confidence", "SA_IF_Flag_Freq", "district"],
                  key=lambda c: c.map(tier_order) if c.name == "SA_Confidence" else c,
                  ascending=[True, False, True])
     .to_csv(out / "anomaly_seasonally_adjusted.csv", index=False))
    sa_compare.to_csv(out / "anomaly_raw_vs_adjusted.csv", index=False)
    ix_effective.to_csv(out / "index_effective_weights.csv", index=False)
    ix_oat.to_csv(out / "index_sensitivity_one_at_a_time.csv", index=False)
    ix_mc.to_csv(out / "index_sensitivity_monte_carlo.csv", index=False)
    ix_pca.to_csv(out / "index_pca_crosscheck.csv", index=False)
    for name, rr in ix_ranges.items():
        rr.to_csv(out / f"index_rank_range_{name.lower()}.csv")

    # 9. Persist fitted models --------------------------------------------------------------
    joblib.dump(scaler, config.MODELS_DIR / "scaler.pkl")
    joblib.dump(kmeans, config.MODELS_DIR / "kmeans_model.pkl")
    joblib.dump(iso, config.MODELS_DIR / "isolation_forest.pkl")
    joblib.dump(result["model"], config.MODELS_DIR / "forecast_model.pkl")

    # 10. Machine-readable summary of headline metrics, used by the README ------------------
    summary = {
        "records_analysed": int(len(df_clean)),
        "districts": int(df_clean["district"].nunique()),
        "period_start": str(df_clean["timestamp"].min().date()),
        "period_end": str(df_clean["timestamp"].max().date()),
        "panel_cells": int(len(features)),
        "peak_month": config.MONTH_LABELS[int(np.argmax(seasonal.values))],
        "top_demand_district": str(top_d.index[0]),
        "top_accident_district": str(acc_d.index[0]),
        "top_accident_driver": str(importance.index[0]),
        "accident_oos_r2_random_folds": float(oos_r2.loc[0, "R2"]),
        "accident_oos_r2_leave_districts_out": float(oos_r2.loc[1, "R2"]),
        "accident_top_driver_permutation": str(perm_single.index[0]),
        "accident_top_driver_shap": str(shap_table.index[0]),
        "accident_top_correlation_block": str(perm_blocks.index[0]),
        "congestion_irr_per_sd_pooled": float(fe_pooled["Congestion IRR per 1 SD"]),
        "congestion_irr_per_sd_district_month_fe": float(fe_strict["Congestion IRR per 1 SD"]),
        "congestion_p_district_month_fe": float(fe_strict["p (district-clustered)"]),
        "n_clusters": int(k_opt),
        "silhouette_score": round(float(cluster_validation.loc[0, "Score"]), 3),
        "n_anomalies": int(features["Anomaly"].sum()),
        "anomaly_pct": round(100 * float(features["Anomaly"].mean()), 1),
        "anomalies_high_confidence": int(tiers.get("High", 0)),
        "anomalies_medium_confidence": int(tiers.get("Medium", 0)),
        "anomalies_low_confidence": int(tiers.get("Low", 0)),
        "anomalies_stable_in_isolation_forest": int(features["Stable_Anomaly"].sum()),
        "anomalies_raw_share_feb_or_jun_pct": float(sa_compare.loc[0, "Share of flags in Feb or Jun (%)"]),
        "sa_anomalies": int(features["SA_Anomaly"].sum()),
        "sa_anomalies_high_confidence": int(sa_tiers.get("High", 0)),
        "sa_anomalies_high_confidence_one_off": int(((features["SA_Confidence"] == "High")
                                                     & (features["SA_Pattern"] == "One-off")).sum()),
        "sa_anomalies_share_feb_or_jun_pct": float(sa_compare.loc[1, "Share of flags in Feb or Jun (%)"]),
        "sa_anomalies_also_raw_flags": int(sa_compare.loc[0, "Flagged by both views"]),
        "infra_index_district_rho_min": float(ix_mc.loc[0, "District rho (min)"]),
        "pressure_index_district_rho_min": float(ix_mc.loc[1, "District rho (min)"]),
        "pressure_index_top3_identical_pct": float(ix_mc.loc[1, "Draws with identical top-3 (%)"]),
        "pressure_index_largest_rank_range": int(ix_mc.loc[1, "Largest rank range (places)"]),
        "forecast_model": "Fourier-SARIMAX (annual harmonics, ARMA errors, log1p scale)",
        "forecast_fourier_k": int(result["fourier_k"]),
        "forecast_error_order": list(result["best_order"]),
        "forecast_mae": float(result["metrics"].loc[0, "Value"]),
        "forecast_rmse": float(result["metrics"].loc[1, "Value"]),
        "forecast_mape_pct": float(result["metrics"].loc[2, "Value"]),
        "forecast_pi95_coverage_pct": float(result["metrics"].loc[4, "Value"]),
        "forecast_missing_days_left_missing": int(n_missing),
        "forecast_holdout_observed_days": int(result["metrics"].loc[5, "Value"]),
        "forecast_cv_folds": int(seasonal_cv["Folds"]),
        "forecast_cv_mae": float(seasonal_cv["MAE"]),
        "forecast_cv_mape_pct": float(seasonal_cv["MAPE (%)"]),
        "forecast_cv_mae_seasonal_naive": float(snaive_cv["MAE"]),
        "forecast_cv_mae_previous_arima": float(old_cv["MAE"]),
        "forecast_cv_mape_previous_arima_pct": float(old_cv["MAPE (%)"]),
    }
    with open(config.PROCESSED_DIR / "pipeline_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Pipeline complete. Summary: %s", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
