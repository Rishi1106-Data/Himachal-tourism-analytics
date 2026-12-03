# Methodology

This document describes the end-to-end analytical methodology implemented
in `src/pipeline.py` and narrated in `notebooks/Himachal_Tourism_Analysis.ipynb`.

## 1. Data ingestion & validation

`src/data_preprocessing.py::load_dataset` reads the raw CSV and parses
`timestamp`. `validate_dataset` then checks:

- **Schema completeness** — every expected column is present, no
  unexpected columns silently distort downstream logic.
- **Plausible-range checks** — each numeric field is compared against a
  physically reasonable range (e.g. latitude 30.0–33.5°N for Himachal
  Pradesh, `tourist_safety_risk` in [0, 1]).
- **Temporal span** — confirms the record window and counts unparseable
  timestamps.

This "fail loudly, not silently" step exists so a corrupted or
schema-drifted future extract is caught before it can bias any figure.

## 2. Data-quality profiling

- **Missing values** (`missing_report`) — count and percentage per column.
- **Duplicates** (`duplicate_report`) — exact full-row duplicates and
  duplicates on the natural key `(vehicle_id, timestamp)`.
- **Outliers** (`outlier_report`, `iqr_bounds`) — Tukey's IQR rule
  (`[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`) applied to the six continuous fields.

## 3. Cleaning (`clean_data`)

1. Drop exact duplicate rows and rows with unparseable timestamps.
2. Impute residual numeric nulls with the column **median**, categorical
   nulls with the column **mode** — applied only where nulls actually
   exist, so a complete extract is a no-op.
3. Derive `year`, backfill `month` / `weekend_flag` if absent.
4. Canonicalise district name spelling variants (`DISTRICT_CANON` in
   `src/config.py`).
5. **Winsorise** `speed_kmph` and `congestion_index` to their IQR fences
   (clip, don't drop) — preserves sample size while limiting the leverage
   of extreme sensor glitches on means and distance-based models.

## 4. Feature engineering — the analytical panel

Tourism-planning decisions are made at the **district / month** level, not
the individual-trip level, so `build_panel()` aggregates the ~100k cleaned
trip rows into a **District x Year x Month panel** (12 districts x 2 years
x 12 months = 288 rows) with:

- Volume & mobility aggregates (`Total_Tourists`, `Avg_Speed`,
  `Avg_Congestion`, `Unique_Vehicles`, …)
- Safety aggregates (`Accidents`, `Avg_Safety_Risk`, `Max_Safety_Risk`)
- Two **transparent composite indices**, built only from observed signals
  with fixed, documented weights (no fitted or fabricated targets):
  - `Infrastructure_Index = 100 × (0.40·GPS + 0.25·(1−congestion) + 0.20·(1−intermittent share) + 0.15·(1−mountain share))`
  - `Tourist_Pressure_Index = 100 × (0.50·tourist volume + 0.30·congestion + 0.20·occupancy)`
    (each input min-max scaled to [0, 1] before weighting)
- `Accident_Rate_per1k` — accidents normalised per 1,000 trip records, so
  districts with different traffic volumes are compared fairly.

## 5. Exploratory data analysis

Six core figures (monthly demand, calendar seasonality, district ranking,
accident burden, vehicle-type mix, distribution/weather effects) plus a
Pearson correlation heat-map over the panel indicators. See
`src/exploratory_analysis.py`.

## 6. Statistical hypothesis testing (α = 0.05)

| Test | Question | Method |
|---|---|---|
| H1 | Does mean speed differ by road type? | One-way ANOVA |
| H2 | Does safety risk differ weekend vs weekday? | Welch's t-test |
| H3 | Is accident occurrence associated with weather? | Chi-square test of independence |
| H4 | Are congestion and safety risk correlated? | Pearson correlation |

Formal tests are reported honestly, including any test that fails to
reject the null — see `data/processed/hypothesis_test_results.csv` for the
values from the most recent pipeline run.

## 7. Unsupervised segmentation (K-Means)

- Features are standardised (`StandardScaler`) over
  `CLUSTER_FEATURES` (pressure, accidents, congestion, safety risk,
  infrastructure, mountain share).
- **k** is chosen by maximum **silhouette score** over k = 2…8,
  cross-checked against the elbow (inertia) curve.
- The partition is validated with three complementary internal indices:
  silhouette, Davies–Bouldin, and Calinski–Harabasz.
- Clusters are auto-labelled in business terms (e.g. *"High-pressure
  tourism hotspot"*, *"Elevated-accident corridor"*) from the ranking of
  each cluster's mean pressure and accident indicators — not from
  arbitrary cluster IDs.
- The result is visualised in 2-D via PCA (first two components, with
  the explained-variance ratio reported alongside the plot).

## 8. Hotspot detection

`src/hotspot_detection.py` combines three already-computed, observed
signals into an actionable hotspot view: top districts by raw demand,
top districts by accident rate per 1,000 trips, and district-months
already flagged by the clustering step as high-pressure or
elevated-accident regimes. A Random-Forest regressor (`Accidents ~`
panel features) then ranks the observed correlates of accident counts by
impurity-based feature importance, to help prioritise interventions at
the identified hotspots.

## 9. Anomaly detection

An Isolation Forest (5% contamination prior, 300 trees) is fit on the
same standardised feature block used for clustering, flagging
district-months whose combination of demand/congestion/accidents is
unusual enough to warrant manual review. Anomalies are cross-checked by
comparing mean indicators for normal vs anomalous cells and by overlaying
them on the existing PCA map.

## 10. Time-series forecasting

- Trip-level records are aggregated to a **daily** total and reindexed
  onto a complete calendar; missing sensor days are filled by **time
  interpolation**.
- Stationarity is checked with an Augmented Dickey-Fuller test.
- The daily series has a strong **annual** cycle (≈480 tourists/day in
  February vs ≈1,800 in June) and an essentially flat weekly profile, so a
  non-seasonal ARIMA cannot represent it. The main model is a regression of
  `log(1 + demand)` on **annual Fourier terms** (K sine/cosine pairs, period
  365.25 days) with **ARMA(1,1) errors** (`fit_fourier_sarimax()`).
  Weekly seasonal terms were tested and gave no improvement.
- K is chosen from {3, 4, 5, 6, 8} by **rolling-origin cross-validation on
  the training data only**, so the final holdout is never used for any
  modelling choice.
- The final 60 days are held out as an unseen test set; accuracy is reported
  as **MAE**, **RMSE**, and **MAPE**, plus the empirical coverage of the 95%
  prediction interval (intervals are built on the log scale and
  back-transformed).
- `rolling_origin_cv()` repeats the comparison over 9 expanding-window
  folds (60-day horizon, a new origin every 30 days, ≥ 420 training days)
  against four references: a **naive** forecast, a **seasonal-naive**
  forecast (value 364 days earlier), a 50/50 **blend**, and the earlier
  **AIC-selected ARIMA** (`select_arima()`, kept for comparison only).
  A single holdout can be lucky or unlucky; the fold average is the fairer
  guide.

## 11. Driver analysis

A Random-Forest regressor predicts panel-level `Accidents` from ten
observed features (volume, speed, congestion, safety risk, GPS,
mountain-road share, bad-weather share, weekend share, and the two
composite indices). Impurity-based feature importances rank the strongest
observed correlates — this is an **associative**, not causal, ranking.

## Known limitations

- The composite indices (`Infrastructure_Index`, `Tourist_Pressure_Index`)
  are transparent, fixed-weight formulas over observed proxies — they are
  **not** audited, ground-truth infrastructure or capacity measurements.
- Anomaly labels are unsupervised; there is no verified incident register
  to validate precision/recall against.
- The forecast models the annual cycle with Fourier terms, but with only
  ~2 yearly cycles the seasonal shape is estimated from little history. In
  cross-validation it ties the seasonal-naive baseline rather than beating
  it, and its 95% prediction intervals under-cover in the high season.
  More years of data would help (see README → Future Scope).
- Random-Forest feature importance describes association strength within
  this dataset, not a causal mechanism.
