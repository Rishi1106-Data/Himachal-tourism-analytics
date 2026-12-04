# Methodology

This document describes the end-to-end analytical methodology implemented
in `src/pipeline.py` and narrated in `notebooks/Himachal_Tourism_Analysis.ipynb`.

The sections follow the seven stages of the business research process. Stages
1–3 (research problem, research questions, information areas and research
design) and the decisions in Stage 7 are written up in
[`research_report.md`](research_report.md).

| Research stage | Sections of this document |
|---|---|
| 1–3. Problem, information areas, research design | see [`research_report.md`](research_report.md) |
| 4–5. Sampling design & data collection | 1–4 |
| 6. Data analysis & interpretation | 5–13 |
| 7. Reporting & presentation | Known limitations; decisions in `research_report.md` |

> **Stages 4–5 — Sampling design & data collection**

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

> **Stage 6 — Data analysis & interpretation**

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

Because the tests run on ~100k trips, three checks are added so that
"significant" is not mistaken for "important" or "certain":

- **Effect sizes** — η² (H1), Cohen's d (H2), Cramér's V (H3) and r (H4),
  labelled with Cohen's conventional small / medium / large cut-offs.
- **Cluster-robust p-values** — each test is re-run as the equivalent
  regression (OLS for H1, H2 and H4; logistic regression for H3) with standard
  errors clustered by district-month (288 clusters), because trips in the same
  district-month share conditions and are not independent.
- **Holm correction** across the four tests, applied to both the classical and
  the cluster-robust p-values. A hypothesis is reported as supported only if
  the Holm-adjusted cluster-robust p-value is below 0.05.

If any expected count in the H3 contingency table is below 5, the smallest
weather category is merged into the next smallest and the test is repeated as a
sensitivity check (currently Snow → Fog; the conclusion does not change).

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
the identified hotspots. That first-pass ranking is re-examined in section 11.

## 9. Anomaly detection

An Isolation Forest (5% contamination prior, 300 trees) is fit on the
same standardised feature block used for clustering, flagging
district-months whose combination of demand/congestion/accidents is
unusual enough to warrant manual review. Anomalies are cross-checked by
comparing mean indicators for normal vs anomalous cells and by overlaying
them on the existing PCA map.

**Trustworthiness checks** (no incident register exists, so these are
indirect):

- `isolation_stability()` refits the Isolation Forest over 30 seeds at
  contamination 2%, 5% and 10% and records, for every cell, the share of
  seeds that flag it. A cell flagged in ≥ 80% of seeds at 5% is *stable*.
- `second_opinion_detectors()` runs two differently built detectors at the
  same 5% rate: Local Outlier Factor (local density, 20 neighbours) and a
  robust Mahalanobis distance from a Minimum Covariance Determinant fit
  (global, elliptical). `detector_overlap()` reports their Jaccard overlap.
- `confidence_table()` assigns tiers: **High** = stable Isolation-Forest flag
  that LOF or MCD also flags; **Medium** = stable only; **Low** = baseline
  flag that is seed-dependent. The baseline `Anomaly` column (seed 42) is
  unchanged.

**Seasonally adjusted view.** The baseline features are not seasonally
adjusted, so its flags are mostly June and February extremes.
`seasonally_adjust()` removes, from each feature (log1p for `Total_Tourists`
and `Accidents`), its district mean and its calendar-month mean and adds back
the overall mean — the residual of an additive district + month model.
`seasonally_adjusted_anomalies()` re-runs the Isolation Forest, the 30-seed
stability check and both second-opinion detectors on these residuals and
assigns the same High / Medium / Low tiers (`SA_*` columns). A flagged cell
whose district and calendar month is also flagged in the other year is marked
*Recurring* (more likely a district-specific seasonal pattern), otherwise
*One-off*. `compare_raw_and_adjusted()` summarises both views. With two years
of data each district-month has only one comparison year, so the adjustment is
approximate.

A flag still means "the data pattern is unusual", never "an incident
occurred".

## 10. Time-series forecasting

- Trip-level records are aggregated to a **daily** total on a complete
  calendar. Days 28–31 of every month have no records (79 of 727 days); they
  are **left missing**, not interpolated. SARIMAX and ARIMA are state-space
  models and skip missing observations through the Kalman filter, and every
  error metric and interval-coverage figure is computed on **observed days
  only**. The naive baseline uses the last observed value; the seasonal-naive
  baseline interpolates a missing lag day from training data only.
  (An earlier version interpolated the whole series before splitting it,
  which let the first test day leak into the last training value whenever a
  training window ended on a missing day.)
- Stationarity is checked with an Augmented Dickey-Fuller test (on an
  interpolated copy, since ADF needs an unbroken series; descriptive only).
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
composite indices). Impurity-based feature importances give a first-pass
ranking. It is in-sample, biased towards features with many distinct values,
and splits credit unpredictably among correlated inputs, so
`src/driver_analysis.py` re-examines it:

1. **Out-of-district validation** - R² under random 5-fold versus
   leave-districts-out (6-fold `GroupKFold`) cross-validation.
2. **Permutation importance on held-out districts** - the rise in held-out
   squared error when a feature is shuffled (20 repeats per fold), averaged
   over folds, with the share of folds showing a rise.
3. **Correlation blocks** - features are grouped by hierarchical clustering on
   1 - |r| (cut at |r| > 0.70) and each block is shuffled as one unit, so
   correlated features cannot mask each other. Three blocks result: a
   speed/safety-risk/GPS/mountain/weather/infrastructure block, a
   congestion/volume/pressure block, and weekend share.
4. **SHAP** (`TreeExplainer`) - mean |SHAP| per feature plus the direction of
   its effect (Spearman of feature value vs SHAP value).
5. **Fixed-effects count regression** - a Poisson GLM of `Accidents` with
   `log(Trip_Records)` as exposure and standardised predictors, built up in five
   steps: congestion only; + weather, weekend share and occupancy; + district
   fixed effects; + calendar-month fixed effects; and a sensitivity model that
   also adds safety risk and speed (likely *consequences* of congestion and
   road conditions rather than independent causes, so excluded from the
   preferred model). Standard errors are clustered by district; because there are
   only 12 clusters an HC1 p-value is reported alongside. Within-district VIFs
   of the covariates are all below 1.3.

These checks show how much of the headline association survives stricter
comparisons; they do not make the analysis causal - anything that varies within
a district-month can still drive both congestion and accidents.

## 12. Robustness of the composite indices

`src/index_sensitivity.py` asks whether the district rankings depend on the
judgement-call weights, using no outside data:

- `effective_weights()` - nominal weight versus effective influence (weight x
  component spread, normalised). A near-constant component contributes little
  whatever its nominal weight.
- `one_at_a_time()` - each weight scaled by 0.8 and 1.2 in turn (weights
  renormalised), comparing district rankings with the baseline.
- `monte_carlo()` - all weights scaled jointly by U(0.8, 1.2), 2,000 draws;
  reports rank correlations, top-3 retention and each district's best-to-worst
  rank.
- `pca_crosscheck()` - first principal component of each index's standardised
  components, compared with the fixed-weight index (Spearman, Kendall).

Stability to the weights shows the ranking is driven by the components; it
does not validate the indices against official records.

> **Stage 7 — Reporting & presentation**

## 13. Simulation check (planted effects)

`src/simulation_check.py` (run separately: `python -m src.simulation_check`)
tests the method rather than the data.

- **Calibration.** The M3 fixed-effects Poisson model is fitted on the real
  panel. Its linear predictor without the congestion term (district effects,
  month effects, other covariates, trips as exposure) is kept, and the
  negative-binomial over-dispersion is estimated by moments (≈ 0 here, so
  the simulated counts are effectively Poisson).
- **Recovery.** Congestion IRRs of 1.0, 1.1, 1.2, 1.3 and 1.5 per SD are
  planted; for each, 500 count vectors are drawn and the same model is
  refitted. Reported: mean estimate (bias), 95% CI coverage, and the share
  with p < 0.05 under district-clustered SEs, the same with a t(G − 1)
  reference (G = 12 districts), and HC1.
- **Between versus within.** Accidents are generated from district-mean and
  month-mean congestion only (no within effect); the pooled and fixed-effects
  models are compared.
- **Sample size.** Panels of 4 and 6 years are built by re-using, for each
  district and calendar month, the covariates of a randomly chosen real year,
  and the recovery study is repeated.
- **Anomaly recall.** Ten random district-months are shifted by 2, 3 or 4
  residual SDs (tourists and accidents on the log scale, congestion) in a
  random direction, 50 times per size; recall of the raw and seasonally
  adjusted Isolation Forests is recorded. Composite indices are not
  recomputed for the shifted cells, a simplification.

Key results: estimates are unbiased; uncorrected clustered p-values give 11.8%
false positives with 12 districts (8.0% with t(11), 7.6% with HC1); 80% power
for an IRR of 1.2 needs about 4–6 years; the seasonally adjusted detector
recalls inserted anomalies better (83% vs 55% at 4 SD).

## Known limitations

- The composite indices (`Infrastructure_Index`, `Tourist_Pressure_Index`)
  are transparent, fixed-weight formulas over observed proxies. Their
  rankings are robust to +/-20% weight changes (section 12) but they are
  **not** validated against audited infrastructure or capacity records.
- Anomaly labels are unsupervised; there is no verified incident register
  to validate precision/recall against. Stability and second-detector checks
  (section 9) raise confidence but do not replace that. The raw flags are
  mostly seasonal extremes; the seasonally adjusted view addresses this, but
  with two years of data it cannot separate a pattern that repeats in both
  years from a district-specific season.
- The forecast models the annual cycle with Fourier terms, but with only
  ~2 yearly cycles the seasonal shape is estimated from little history.
  Averaged over cross-validation folds it does not beat the seasonal-naive
  baseline (it misses most in June and July), and its 95% prediction
  intervals under-cover in the high season.
  More years of data would help (see README → Future Scope).
- Accident-driver results (section 11) describe association within this
  dataset, not a causal mechanism: fixed effects remove district and
  calendar-month confounding but not within-district-month confounders, and
  12 clusters make clustered standard errors too small — the simulation check
  (section 13) measures 11.8% false positives at a nominal 5%; report a t(11)
  correction or a wild cluster bootstrap.
