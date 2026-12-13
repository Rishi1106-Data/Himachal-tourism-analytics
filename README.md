<div align="center">

# 🏔️ Himachal Tourism Analytics

### Data-Driven Analysis of Tourist Vehicle Movement for Tourism Planning & Public Safety in Himachal Pradesh

*An end-to-end analytics pipeline — cleaning, statistical inference, unsupervised segmentation, anomaly detection, and time-series forecasting — applied to 100,000 tourist-vehicle movement records across 12 districts.*

**Author:** [Rishiraj Karn](https://www.linkedin.com/in/rishi1106/) — M.Sc. Data Science & Management, IIT Ropar & IIM Amritsar<br>
**Faculty Guide:** [Prof. Abhilasha Nanda](https://www.linkedin.com/in/abhilasha-nanda-191a7a32/), IIT Ropar (School of AIDE)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-SARIMAX-8A2BE2)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: PEP8](https://img.shields.io/badge/code%20style-PEP8-000000.svg)](https://peps.python.org/pep-0008/)
[![Status](https://img.shields.io/badge/status-active-success.svg)]()
[![Research Report](https://img.shields.io/badge/📄_Research_Report-read-0A66C2)](https://github.com/Rishi1106-Data/Himachal-tourism-analytics/blob/main/docs/research_report.md)

<img src="images/dashboard.png" alt="Himachal Tourism Analytics summary dashboard" width="850">

</div>

> 📄 **Read the full research report:** [Research Report — seven-stage study, research questions and decisions for managers](https://github.com/Rishi1106-Data/Himachal-tourism-analytics/blob/main/docs/research_report.md)

---

## Table of Contents

- [📄 Research Report](https://github.com/Rishi1106-Data/Himachal-tourism-analytics/blob/main/docs/research_report.md)

- [Project Overview](#project-overview)
- [Research Motivation](#research-motivation)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Novelty](#novelty)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Project Architecture](#project-architecture)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Technologies Used](#technologies-used)
- [Visualizations](#visualizations)
- [Interactive Dashboard](#interactive-dashboard)
- [Business Insights](#business-insights)
- [Results](#results)
- [Business Value by Stakeholder](#business-value-by-stakeholder)
- [Ethical Considerations](#ethical-considerations)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)

---

## Project Overview

Himachal Pradesh's economy depends heavily on tourism, but the same seasonal
influx that sustains local livelihoods also strains mountain roads,
infrastructure, and emergency services. This project builds a reproducible
analytics pipeline over **100,000 tourist-vehicle movement records**
spanning **12 districts** and **24 months (2023–2024)** to answer a
practical question: *where, when, and why does tourist-vehicle activity
create pressure on infrastructure and safety — and can short-term demand be
forecast well enough to act on?*

The pipeline covers the full applied-analytics lifecycle: schema
validation → data cleaning → feature engineering → exploratory analysis →
formal hypothesis testing → unsupervised segmentation (K-Means) →
anomaly detection (Isolation Forest) → time-series forecasting (annual-Fourier SARIMAX, rolling CV) →
driver analysis (Random Forest, then permutation importance, SHAP and fixed-effects regression) →
robustness checks on anomaly flags and index weights → business and research insights.

> This began as an M.Sc. Data Science & Management dissertation notebook
> and has been restructured here into a modular, tested, and documented
> repository suitable for portfolio review.

## Research Motivation

Tourism authorities and district administrations in hill states routinely
face two linked problems: (1) demand is highly seasonal and spatially
uneven, making capacity planning hard, and (2) mountain-road conditions
(weather, terrain, congestion) create safety risk that is difficult to
prioritise without data. Most publicly available analysis of Himachal
tourism is descriptive (tourist-arrival counts). This project instead asks
whether **structured, checkpoint-style vehicle telemetry** — the kind a
transport or tourism department could plausibly instrument — supports
**segmentation, anomaly flagging, and short-term forecasting** that a real
planning team could act on.

## Problem Statement

Given trip-level tourist-vehicle records (location, time, vehicle type,
weather, congestion, safety-risk score, and accident flag), can we:

1. Identify **distinct tourism-pressure regimes** across districts and
   months, rather than treating demand as uniform?
2. Flag **unusual district-months** that deserve manual operational
   review?
3. **Forecast short-term daily demand** accurately enough to support
   staffing and traffic decisions?
4. Rank the **observed correlates of accidents** to help prioritise
   safety spending?

## Objectives

- [x] Validate and clean a 100k-row, 21-column movement dataset end-to-end.
- [x] Engineer a district-month analytical panel with transparent,
      formula-defined composite indices.
- [x] Run four hypothesis tests at α = 0.05, with effect sizes, district-month
      clustered p-values and a Holm correction for multiple testing.
- [x] Segment district-months into tourism-pressure regimes via K-Means,
      validated with silhouette / Davies–Bouldin / Calinski–Harabasz.
- [x] Detect anomalous district-months with Isolation Forest.
- [x] Forecast daily demand with a seasonal model (annual Fourier terms +
      ARMA errors), report MAE / RMSE / MAPE on a genuine 60-day holdout,
      and compare it with naive, seasonal-naive and the earlier ARIMA using
      9-fold rolling-origin cross-validation.
- [x] Rank observed accident correlates with a Random-Forest regressor, then
      stress-test that ranking: permutation importance on held-out districts,
      SHAP, correlation-block importance, and Poisson fixed-effects regression.
- [x] Check how far the anomaly flags can be trusted without an incident
      register: 30 seeds x 3 contamination levels, plus two second-opinion
      detectors (Local Outlier Factor, robust Mahalanobis).
- [x] Test whether the composite-index rankings depend on their weights
      (+/-20% perturbation, 2,000 draws) and compare with a PCA weighting.
- [x] Package everything as a tested, reproducible, documented repository.

## Novelty

- **Transparent composite indices, not black-box scores.** The
  `Infrastructure_Index` and `Tourist_Pressure_Index` are fixed-weight
  formulas over *observed* signals only — every input and weight is
  documented in [`docs/methodology.md`](docs/methodology.md), so nothing
  is a fabricated or fitted target — and their district rankings are
  stress-tested against +/-20% weight changes and a PCA cross-check.
- **Cluster labels that mean something to a planner.** Rather than
  reporting opaque cluster IDs, clusters are auto-named from the ranking
  of their pressure/accident indicators (e.g. *"High-pressure tourism
  hotspot"*, *"Elevated-accident corridor"*).
- **Honest evaluation.** The hypothesis-testing section reports a
  **non-significant result** (H2) rather than only significant ones, and
  the forecast is benchmarked against naive baselines in rolling
  cross-validation — where it does *not* beat the seasonal-naive baseline —
  and its prediction-interval under-coverage is reported, not hidden.
- **Reusable package, not a monolithic notebook.** All logic lives in an
  importable `src/` package with docstrings, so the same functions power
  the notebook, the CLI pipeline (`python -m src.pipeline`), and any
  future dashboard or API.

## Dataset

| | |
|---|---|
| **File** | `data/raw/himachal_tourism_100k.csv` |
| **Rows** | 100,000 trip/checkpoint records |
| **Columns** | 21 |
| **Period** | 2023-01-01 → 2024-12-27 |
| **Districts** | 12 (all districts of Himachal Pradesh) |
| **Grain** | One row per vehicle-movement sensor/checkpoint event |

Full field-by-field documentation, plausible ranges, and a provenance note
are in [`data/data_dictionary.md`](data/data_dictionary.md). In short: this
is a structured, IoT-checkpoint-style dataset designed to emulate the shape
and statistical texture of real vehicle-movement telemetry (GPS pings,
congestion sensors, weather feeds), used here as a stand-in for the kind of
data a district transport/tourism authority would collect from toll points,
parking sensors, and highway cameras. Vehicle identifiers are synthetic.

## Methodology

The full methodology — schema validation, cleaning rules, panel
construction, hypothesis-test design, clustering procedure, anomaly
detection, and forecasting procedure — is documented in
[`docs/methodology.md`](docs/methodology.md).

The project is also written up as a research study in
[`docs/research_report.md`](docs/research_report.md), following the seven
stages of the business research process: problem identification, information
areas, research design, sampling design, data collection, analysis and
interpretation, and reporting. It states four research questions, answers each
one, and ends with a *Decision for the manager* table.

Pipeline summary:

```
Raw CSV (100,000 rows, 21 cols)
        │
        ▼
Schema & range validation  ──▶  missing-value / duplicate / IQR-outlier profiling
        │
        ▼
Cleaning: dedupe · impute · district-name canonicalisation · winsorise
        │
        ▼
Feature engineering: District × Year × Month panel (288 rows)
   + Infrastructure_Index + Tourist_Pressure_Index + Accident_Rate_per1k
        │
        ├──▶ EDA (6 figures) + correlation heat-map
        ├──▶ Hypothesis testing (ANOVA, Welch t, χ², Pearson r)
        ├──▶ K-Means clustering  →  cluster validation → PCA view
        ├──▶ Hotspot detection (demand / safety / cluster-based)
        ├──▶ Isolation Forest anomaly detection + stability / 2nd-detector checks
        ├──▶ Index weight sensitivity (+/-20%) + PCA cross-check
        ├──▶ Daily-series seasonal forecasting (60-day holdout + rolling CV)
        └──▶ Random-Forest accident drivers → permutation · SHAP · fixed-effects regression
        │
        ▼
Business & research insights → processed CSVs + serialized models
```

## Project Architecture

```mermaid
flowchart TD
    A["Raw CSV<br/>data/raw/himachal_tourism_100k.csv"] --> B["data_preprocessing.py<br/>load · validate · clean"]
    B --> C["feature_engineering.py<br/>District x Year x Month panel"]
    C --> D["exploratory_analysis.py<br/>EDA figures + hypothesis tests"]
    C --> E["clustering.py<br/>K-Means + PCA"]
    E --> F["hotspot_detection.py<br/>demand / safety hotspots + RF drivers"]
    E --> G["anomaly_detection.py<br/>Isolation Forest + stability + LOF/MCD"]
    E --> F2["driver_analysis.py<br/>permutation · SHAP · fixed effects"]
    C --> S["index_sensitivity.py<br/>weights +/-20% · PCA check"]
    B --> H["forecasting.py<br/>daily series + seasonal SARIMAX + CV"]
    D & E & F & F2 & G & H & S --> I["visualization.py<br/>shared styling + figure export"]
    I --> J["images/*.png"]
    E & F & F2 & G & H & S --> K["pipeline.py<br/>orchestration"]
    K --> L["data/processed/*.csv<br/>+ models/*.pkl"]
    subgraph Notebook
      M["notebooks/Himachal_Tourism_Analysis.ipynb<br/>narration + figures + insights"]
    end
    B & C & D & E & F & F2 & G & H & S --> M
```

## Machine Learning Pipeline

```mermaid
flowchart LR
    DC["Data Collection<br/>(checkpoint telemetry)"] --> PP["Preprocessing<br/>validate · clean · impute"]
    PP --> EDA["EDA<br/>demand · seasonality · mix"]
    EDA --> FE["Feature Engineering<br/>District x Month panel"]
    FE --> CL["Clustering<br/>K-Means (k selected by silhouette)"]
    CL --> HS["Hotspot Detection<br/>demand / safety / RF drivers"]
    HS --> AD["Anomaly Detection<br/>Isolation Forest"]
    AD --> VZ["Visualization<br/>14 exported figures"]
    VZ --> IN["Insights<br/>business + research + limitations"]
```

## Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3.11 |
| Data handling | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Statistics | SciPy (ANOVA, t-tests, χ², Pearson r, Spearman), statsmodels (Poisson fixed-effects GLM) |
| Machine learning | scikit-learn (KMeans, IsolationForest, LocalOutlierFactor, MinCovDet, RandomForestRegressor, PCA, StandardScaler), SHAP |
| Time series | statsmodels (SARIMAX with annual Fourier terms, ARIMA baseline, ADF test) |
| Model persistence | joblib |
| Notebook | Jupyter |
| Environment | pip / conda (`requirements.txt`, `environment.yml`) |

## Visualizations

All figures below are generated by `src/pipeline.py` from the raw dataset —
nothing here is a mockup.

<table>
<tr>
<td width="50%">

**Monthly demand & seasonality**
<img src="images/tourist_flow.png" width="100%">

</td>
<td width="50%">

**Tourist volume by district**
<img src="images/top_districts.png" width="100%">

</td>
</tr>
<tr>
<td width="50%">

**Accident rate by district**
<img src="images/heatmap.png" width="100%">

</td>
<td width="50%">

**K-Means clusters (PCA projection)**
<img src="images/clustering.png" width="100%">

</td>
</tr>
<tr>
<td width="50%">

**Correlation matrix — panel indicators**
<img src="images/correlation_matrix.png" width="100%">

</td>
<td width="50%">

**60-day seasonal forecast vs actual**
<img src="images/forecast_vs_actual.png" width="100%">

</td>
</tr>
<tr>
<td width="50%">

**Forecast models — rolling cross-validation**
<img src="images/forecast_model_comparison.png" width="100%">

</td>
<td width="50%"></td>
</tr>
</table>

More figures (vehicle-type mix, weather/speed distributions, cluster
sizing, k-selection diagnostics, Isolation-Forest anomalies on the PCA
map, Random-Forest accident-driver importance, SHAP summary, the
congestion fixed-effects forest plot, anomaly-flag stability, and index
weight-sensitivity rank ranges) are in
[`images/`](images/) and rendered inline in the notebook.

## Interactive Dashboard

**[Open the dashboard on Tableau Public](https://public.tableau.com/app/profile/rishiraj.karn/viz/HimachalPradeshTourist-VehicleAnalysisSimulatedData/1_DistrictOverview)**

> Built on the **simulated** dataset described in [Dataset](#dataset). Every page says so;
> no figure on it is an official Himachal statistic.

| Page | What it shows |
|---|---|
| 1. District Overview | Map of the 12 districts (bubble size = tourists, colour = accident rate per 1,000 trips) and tourists by district, coloured by each district's most frequent segment |
| 2. Seasonality and Segments | District × month heatmap of tourist volume, and the average tourists, congestion and accident rate of each K-Means segment |
| 3. Forecast and Anomalies | Daily tourists with the 60-day hold-out forecast and 95% interval, and the 15 anomaly district-months coloured by confidence |

### Page 1: District Overview

![Dashboard page 1: District Overview](dashboard/dashboard_district_overview.png)

### Page 2: Seasonality and Segments

![Dashboard page 2: Seasonality and Segments](dashboard/dashboard_seasonality_segments.png)

### Page 3: Forecast and Anomalies

![Dashboard page 3: Forecast and Anomalies](dashboard/dashboard_forecast_anomalies.png)

The workbook (`dashboard/Himachal_Tourism_Dashboard.twbx`), its data and the script that builds
the data are in [`dashboard/`](dashboard/).

## Business Insights

From the most recent pipeline run (`data/processed/pipeline_summary.json` and
the result tables in `data/processed/`). The data is a structured stand-in, so
these show what the method would tell a planner; they need confirming on
official data before acting on them.

1. **Plan summer capacity for a few districts.** Demand peaks in **June**, and
   the *high-pressure hotspot* segment is mostly May–June in Kullu, Shimla,
   Mandi, Bilaspur, Sirmaur and Solan — about 2.4× the tourists of a
   low-strain month and the worst congestion. **Kullu** carries the highest
   volume overall. Extra traffic staff, parking and sanitation belong there in
   May–July.
2. **Spend on road safety in the mountain districts, all year.** The
   *elevated-accident corridor* — nearly every month of Kinnaur, Lahaul &
   Spiti, Chamba and Kullu — has **12.4 accidents per 1,000 trips**, about 4×
   the low-strain zone (3.1). The risk comes from terrain, not just the season.
   **Kinnaur** has the highest accident rate of any district.
3. **Easing congestion alone will not cut accidents.** Congestion tops the
   first-pass Random-Forest ranking, but SHAP ranks speed first, and once
   district and calendar-month effects are removed the congestion link is no
   longer distinguishable from zero (rate ratio 0.84 per SD, 95% CI 0.67–1.06
   with a small-sample correction). The link reflects busy places and seasons:
   use it to *locate* hotspots, not as proof that congestion management alone
   would reduce accidents.
4. **Tie safety measures to the weather forecast.** Accidents per 1,000 trips
   are **11.0 in fog and 9.8 in rain versus 4.6 in clear weather** (about
   2.1–2.4×). Weather-triggered patrols, warnings and speed advisories are a
   cheap, targeted response.
5. **Do not focus on weekends.** Weekend and weekday safety risk do not differ
   (effect size d = −0.009), so weekend-only safety drives are not supported.
6. **Use the forecast for rostering, with a summer margin.** Daily demand is
   forecastable to **~13% MAPE on the final 60-day holdout** (~17–19% averaged
   over 9 rolling windows). A simple "same day last year" forecast does as well
   across windows, so the **blend of the two** is the safest choice. Errors are
   largest in June–July, so plan extra slack then.
7. **Use the anomaly list as a monthly review checklist.** 15 district-months
   (5.2%) are flagged; the 11 high-confidence raw flags are all June or
   February extremes. After **seasonal adjustment**, 10 high-confidence months
   broke their district's usual pattern (e.g. Bilaspur Nov 2023, Chamba Aug
   2024). Check each against incident logs — a prompt to ask "what happened?",
   not an alert.
8. **Fix the data before using it for budgets.** `sensor_continuity` carries a
   20% weight in the infrastructure index but only ~2% of its real influence,
   so that sensor data needs improving or the index revising. The simulation
   check shows that **at least 4–6 years** of real data are needed before
   smaller within-district effects can be detected reliably.

## Results

| Component | Headline metric |
|---|---|
| Data cleaning | 100,000 rows validated · 0 duplicates found · 263 extreme speed/congestion values winsorised |
| Hypothesis testing | 3 of 4 tests significant at α = 0.05 (see table below) — reported honestly, including the non-significant one |
| Clustering | k = 3 selected by silhouette · **silhouette = 0.487** · PC1+PC2 explain ~87% of variance |
| Anomaly detection | 15 / 288 district-months flagged (5.2%) · 12 stable across 30 seeds · **11 high / 1 medium / 3 low confidence**, 80% of flags in Feb or Jun · seasonally adjusted: **10 high-confidence**, 20% in Feb or Jun, 2 shared with the raw list (see below) |
| Forecasting | Fourier-SARIMAX (K = 4 annual harmonics, ARMA(1,1) errors) · **MAE = 103.4** · **RMSE = 127.1** · **MAPE = 13.4%** on a 60-day holdout, scored on its 54 observed days (previous ARIMA: MAE 130.9, MAPE 16.8%) · 95% interval covered all observed holdout days |
| Driver analysis | `Avg_Congestion` tops impurity and held-out-permutation rankings, but is 3rd by SHAP and its association disappears with district + month fixed effects (rate ratio 0.84/SD, p = 0.10) · RF generalises to unseen districts (R² 0.49 vs 0.44 on random folds) |
| Index robustness | Infrastructure ranking identical in 2,000 weight draws; Pressure top-3 identical in 100% of draws, other districts move ≤ 5 places · PCA weighting agrees (Spearman 0.99 / 0.985 per cell) |

**Tourism segments** (K-Means, k = 3, `data/processed/clustered_dataset.csv`)

| Segment | District-months | Avg tourists / month | Avg congestion | Accidents per 1,000 trips | Avg speed (km/h) | Typical members |
|---|---|---|---|---|---|---|
| **High-pressure tourism hotspot** | 36 | 3,738 | 93.9 (highest) | 5.3 | 39.7 | Summer months (mostly June and May) in Bilaspur, Mandi, Sirmaur, Shimla, Solan and Kullu |
| **Elevated-accident corridor** | 92 | 1,742 | 77.6 | **12.4 (highest)** | 33.3 (slowest) | Nearly every month of the mountain districts Kinnaur, Lahaul & Spiti, Chamba and Kullu (65% mountain roads) |
| **Low-volume / low-strain zone** | 160 | 1,553 | 56.8 (lowest) | 3.1 (lowest) | 51.2 | Off-season months in the lower-hill districts Kangra, Hamirpur, Una, Shimla and Solan |

Segments group **district-months**, not districts, so one district can sit in
different segments in different months (e.g. Kullu in a busy June versus a quiet
February).

**Forecast model comparison** (`data/processed/forecast_cv_summary.csv`) —
9 expanding-window folds, each forecasting 60 days ahead (lower is better).
All scores use **observed days only**: days 28–31 of every month have no
records and are left missing rather than interpolated (see below).

| Model | CV MAE | CV MAPE (%) | 60-day holdout MAPE (%) |
|---|---|---|---|
| Seasonal naive (same weekday, 364 days ago) | **163.6** | 17.5 | 15.8 |
| Blend (SARIMAX + seasonal naive) | 165.9 | **17.4** | **13.2** |
| **Fourier-SARIMAX (K = 4)** | 187.6 | 19.3 | 13.4 |
| ARIMA, AIC grid (previous model) | 401.8 | 53.7 | 16.8 |
| Naive (last value) | 402.8 | 53.4 | 17.8 |

What this says, honestly: modelling the annual cycle cuts cross-validated error
by ~53% against the earlier ARIMA, and the seasonal model is the most accurate
in a typical window (lowest median MAPE, 16.7%). But averaged over all folds it
does **not** beat the simple seasonal-naive baseline: it misses badly in the
June and July folds (31% and 35% MAPE), where two years of history are too
little to pin down the peak. The blend is the safest single choice. Weekly
seasonality was tested and gave no benefit. The 95% prediction intervals
covered ~89% of observed days on average, but only 63% and 76% in the June and
July folds, so they are over-confident in the high season.

**Missing days and an earlier leak.** The earlier version filled days 28–31 by
interpolating over the whole series *before* splitting it into training and
test periods. When a training window ended on a missing day — 6 of the 9 folds
and the final holdout — its last value was partly built from the first test
day, so the baselines had seen a little of the future. Leaving the days missing
removes that leak; it is why the naive and ARIMA errors are higher than in the
earlier version. The state-space SARIMAX and ARIMA handle the gaps directly,
and the seasonal-naive baseline interpolates a missing lag day from training
data only.

**Hypothesis-testing detail** (α = 0.05, from `data/processed/hypothesis_test_results.csv`).
With 100,000 trips almost any difference is "significant", so each test also
reports an **effect size**, a **cluster-robust p-value** (standard errors
clustered by district-month, because trips in the same district-month are not
independent) and a **Holm correction** across the four tests. A hypothesis
counts as supported only if it survives both corrections.

| Test | Statistic | Effect size | p (cluster-robust, Holm) | Supported? |
|---|---|---|---|---|
| H1 — ANOVA: speed ~ road type | F = 5318.7 | η² = 0.096 (medium) | < 0.001 | ✅ Yes |
| H2 — Welch t: safety risk, weekend vs weekday | t = −1.24 | d = −0.009 (negligible) | 0.270 | ❌ No |
| H3 — χ²: accident ~ weather | χ² = 95.5, dof = 4 | V = 0.031 (negligible) | < 0.001 | ✅ Yes, small in absolute terms |
| H4 — Pearson r: congestion ~ safety risk | r = 0.410 | r = 0.41 (medium) | < 0.001 | ✅ Yes |

H2 is not significant and its effect is essentially zero: weekend/weekday
timing does not explain safety-risk differences in this dataset. H3 survives
every correction, but Cramér's V is tiny because accidents are rare (≈ 0.6% of
trips). In relative terms the effect is not small: accidents per 1,000 trips
are 11.0 in fog and 9.8 in rain versus 4.6 in clear weather (≈ 2.1–2.4×). Snow
has only 126 trips, which breaks the chi-square rule of an expected count ≥ 5;
merging Snow into Fog gives the same result (χ² = 95.3, p < 0.001).

### Accident drivers, stress-tested

The first-pass Random-Forest ranking is in-sample and impurity-based, so it was
re-examined four ways (`src/driver_analysis.py`).

**1. Does the model transfer to unseen districts?** Yes: R² is 0.49 when whole
districts are held out (6 folds) versus 0.44 on random folds.

**2. Does the ranking survive other importance methods?** Rank of each feature
(1 = most important; `data/processed/accident_driver_rank_comparison.csv`):

| Feature | Impurity (in-sample) | Permutation (held-out districts) | SHAP |
|---|---|---|---|
| `Avg_Congestion` | **1** | **1** | 3 |
| `Avg_Speed` | 2 | 2 | **1** |
| `Infrastructure_Index` | 3 | 5 | 2 |
| `Total_Tourists` | 4 | 4 | 5 |
| `Avg_Safety_Risk` | 5 | 3 | 4 |

The top spot is method-dependent. Because speed, safety risk, GPS strength,
mountain share, bad-weather share and the Infrastructure Index are mutually
correlated (|r| 0.8–0.97), they were also shuffled **as one block** on held-out
districts: that terrain/speed block raises held-out error by 94%, versus 61%
for the congestion/volume block, so neither can be crowned alone. SHAP also
shows congestion's contribution is concentrated: 10 district-months (3.5% of
the panel) carry 38% of its total SHAP weight, versus 12% for speed — a few
extreme cells rather than a steady push.

**3. Does the congestion link survive stricter comparisons?** Poisson regression
of accident counts (trips as exposure), standardised predictors, congestion
effect as a rate ratio per +1 SD
(`data/processed/accident_fixed_effects_progression.csv`):

| Model | Rate ratio | 95% CI | p (clustered) |
|---|---|---|---|
| M0 congestion only | 1.38 | 1.22 – 1.56 | < 0.001 |
| M1 + weather, weekend, occupancy | 1.28 | 1.20 – 1.37 | < 0.001 |
| M2 + district fixed effects | 1.10 | 1.02 – 1.18 | 0.011 |
| **M3 + district and month fixed effects** | **0.84** | 0.68 – 1.03 | 0.100 |
| M4 M3 + safety risk and speed | 0.99 | 0.61 – 1.59 | 0.952 |

The congestion-accident association shrinks at each step and is gone once
district and calendar-month effects are removed: congested districts and the
summer peak are also riskier for other reasons, and within a district and month
there is no reliable evidence that more congestion means more accidents. This
does *not* show congestion is harmless (the interval is wide) — only that the
headline ranking should not be read as an effect.

### Are the anomaly flags trustworthy?

No incident register exists, so trust was probed indirectly
(`src/anomaly_detection.py`):

| Contamination | Flags / run | Cells ever flagged | Flagged in ≥ 80% of 30 seeds | Mean pairwise Jaccard between seeds |
|---|---|---|---|---|
| 2% | 6 | 10 | 5 | 0.76 |
| **5% (used)** | 15 | 22 | 12 | 0.76 |
| 10% | 29 | 38 | 26 | 0.85 |

Of the 15 baseline flags, 12 are stable and 3 are seed-dependent. Two other
detectors were run on the same data: Local Outlier Factor agrees on 10 of the 15
(Jaccard 0.50) and a robust Mahalanobis distance on only 4 (0.15) — they measure
different kinds of "unusual", so full agreement is not expected. Confidence
tiers (`data/processed/anomaly_confidence.csv`):

- **High (11)** — stable *and* flagged by a second detector: Kullu 2023-06, 2024-02, 2024-06;
  Lahaul & Spiti 2023-06, 2024-02, 2024-06; Kinnaur 2024-06; Mandi 2023-06;
  Shimla 2024-06; Chamba 2024-02; Solan 2023-02.
- **Medium (1)** — stable only: Hamirpur 2023-02.
- **Low (3)** — seed-dependent: Lahaul & Spiti 2023-09, 2023-12, 2024-12.

All 11 high-confidence cells are June (the demand peak) or February (the
trough), i.e. the detector is largely picking out the seasonal extremes; the
features are not seasonally adjusted.

**Seasonally adjusted view** (`anomaly_detection.seasonally_adjusted_anomalies`,
`data/processed/anomaly_seasonally_adjusted.csv`). Each feature has its
district's usual level and its calendar month's usual level removed (counts on
the log scale), and the same Isolation Forest, seed-stability and
second-detector checks are repeated. This asks a different question: which
months are unusual *for that district at that time of year*?

| View | Flags | High confidence | Flags in Feb or Jun | Calendar months covered |
|---|---|---|---|---|
| Raw features | 15 | 11 | 80% | 4 |
| Seasonally adjusted | 15 | 10 | 20% | 7 |

Only 2 cells are flagged by both views (Chamba 2024-02, Solan 2023-02). The
10 high-confidence adjusted flags are Bilaspur 2023-11, Chamba 2024-02 and
2024-08, Hamirpur 2024-01, Kinnaur 2024-02, Lahaul & Spiti 2023-03, 2023-10
and 2024-03, Sirmaur 2024-11 and Solan 2023-02. Lahaul & Spiti in March is
flagged in **both** years, so it is more likely a district-specific seasonal
pattern than a one-off event (marked *Recurring*); the other 8 are *One-off*.
The raw list answers "which months are most extreme?" and the adjusted list
answers "which months broke the usual pattern?"; both are kept.

### Do the composite indices depend on their weights?

Every weight was scaled by up to ±20% (one at a time, and jointly over 2,000
random draws) and district rankings compared with the baseline
(`src/index_sensitivity.py`):

| Index | District ranking under perturbation | PCA cross-check (PC1 vs index) |
|---|---|---|
| Infrastructure | Identical in all 2,000 draws (ρ = 1.00) | Cells ρ = 0.99, districts ρ = 1.00 |
| Tourist Pressure | Top 3 identical in 100% of draws; other districts move ≤ 5 places (min district ρ = 0.89) | Cells ρ = 0.985, districts ρ = 0.90 |

The rankings are driven by the components, not the arbitrary weights. One
component, `sensor_continuity`, barely varies across the panel (std 0.02), so its
nominal 20% weight carries only ≈2% of the Infrastructure Index's real
influence (GPS strength ≈56%). Robustness to weights is not validation: the
indices are still unchecked against official records.

### Does the method find what it should? (simulation check)

The dataset cannot tell us about real Himachal traffic, but it *can* test the
method. `src/simulation_check.py` builds data shaped exactly like the real panel
(same districts, months, trips and covariates), **plants a congestion effect of
known size**, and re-runs the same fixed-effects model 500 times per scenario
(`python -m src.simulation_check`, ~5 minutes; results in
`data/processed/simulation_*.csv`).

<img src="images/simulation_power.png" width="100%">

| Planted within-district effect (IRR per SD) | 1.0 (none) | 1.1 | 1.2 | 1.3 | 1.5 |
|---|---|---|---|---|---|
| Mean estimate | 1.005 | 1.110 | 1.201 | 1.300 | 1.497 |
| Detected, p < 0.05 — clustered SE | 11.8% | 25.4% | 58.2% | 83.8% | 99.2% |
| Detected, p < 0.05 — clustered SE + t(11) | 8.0% | 20.2% | 49.8% | 77.2% | 98.6% |
| 95% CI contains the truth — clustered SE + t(11) | 92.0% | 92.4% | 94.6% | 95.0% | 92.6% |

What it shows:

- **The estimates are unbiased** (within 1% of the planted value in every scenario).
- **With 12 districts, the clustered p-values are too optimistic.** With no real
  effect they report one 11.8% of the time instead of 5%, and the 95% intervals
  cover the truth only 88–92% of the time. Using a t distribution with 11
  degrees of freedom brings this to 8% and 92–95%; a wild cluster bootstrap
  would be the stronger fix for a paper. On the real data the corrected result
  is IRR 0.84, 95% CI 0.67–1.06, p = 0.13 — the conclusion does not change.
- **The model separates "between" from "within".** When congestion is linked
  to accidents *only* across districts and seasons, the pooled model reports
  an effect every time (mean IRR 2.58), while the fixed-effects model correctly
  finds none (mean 0.997). This is the pattern seen in the real data, so the
  real result is what the method should produce if the link is between places
  and seasons only.
- **Two years can only detect large effects.** An effect of 1.2 per SD is
  found about half the time; 1.3 about 77%. With the corrected p-values, 80%
  power for 1.2 needs roughly 4–6 years (75% at 4 years, 91% at 6). Small
  effects (1.1) stay hard to detect even with 6 years (43%). The real interval
  (upper limit 1.06) already rules out effects of 1.1 or more, though.
- **Seasonal adjustment finds inserted anomalies better.** Ten unusual
  district-months were inserted at random 50 times:

| Size of inserted anomaly | Found by raw detector | Found by seasonally adjusted detector |
|---|---|---|
| 2 residual SDs | 23% | 28% |
| 3 residual SDs | 39% | 61% |
| 4 residual SDs | 55% | 83% |

## Business Value by Stakeholder

The analysis surfaces *decision-relevant signals*, not operational
software — each stakeholder below would still need to validate findings
against their own systems before acting.

| Stakeholder | How this analysis could help |
|---|---|
| **State Tourism Department** | Seasonal demand curve and district ranking to prioritise infrastructure and marketing spend. |
| **Traffic Police** | District-level accident-rate ranking, plus the finding that speed/terrain and congestion blocks both associate with accidents, to target enforcement and advisories. |
| **Hotels & Homestays** | Seasonality curve to plan staffing, pricing, and inventory around the June peak and shoulder months. |
| **Restaurants & Local Vendors** | District-level demand ranking to time inventory and staffing near high-traffic areas. |
| **Travel Agencies** | Cluster labels (e.g. high-pressure vs low-strain districts) to set expectations and package itineraries. |
| **Emergency Services** | High-confidence anomalous district-months and accident hotspots to inform readiness positioning. |
| **Infrastructure Planners** | `Infrastructure_Index` components (GPS coverage, congestion, sensor intermittency, mountain-road share) to identify connectivity gaps. |

No claim is made that this dataset or pipeline is currently deployed by
any of the organisations above.

## Ethical Considerations

- **Data privacy & anonymisation.** `vehicle_id` values are synthetic,
  HP-registration-style identifiers and do not correspond to real license
  plates (see the provenance note in `data/data_dictionary.md`). A
  production deployment on real telemetry would need to hash or tokenize
  vehicle identifiers and restrict location-level data to authorised
  roles.
- **Bias & representativeness.** The dataset covers 12 districts over two
  years; findings (e.g. "Kullu has the highest volume") describe *this*
  dataset and should not be assumed to generalise to other years or to
  non-vehicle tourism (rail, foot traffic, homestays booked without a
  vehicle).
- **Composite indices are proxies, not audits.** `Infrastructure_Index`
  and `Tourist_Pressure_Index` are transparent formulas over observed
  signals, explicitly **not** validated against official infrastructure
  or capacity records — they should inform, not replace, an on-the-ground
  assessment.
- **Unsupervised anomaly labels are not incident confirmations.** A
  flagged "anomalous" district-month means the data pattern is unusual,
  not that an incident occurred — it should trigger a human review, not
  an automated action.
- **Responsible use.** This project is intended for academic and
  portfolio purposes. Any operational use on real tourist or vehicle data
  should go through the data owner's privacy, security, and ethics review
  process.

## Limitations

- Composite indices are fixed-weight formulas over observed proxies. Their
  rankings are stable to +/-20% weight changes and agree with a PCA
  weighting, so they reflect the components rather than the weights — but
  they are **still not validated against official infrastructure or capacity
  records**, which needs outside data. One component (`sensor_continuity`)
  barely varies, so its nominal 20% weight carries ≈2% of the real influence.
- Anomaly detection is unsupervised; there is still no verified incident
  register to compute precision/recall against. Stability across seeds and
  agreement with Local Outlier Factor raise confidence in 11 of the 15
  flags, but those are all seasonal extremes, and the robust-Mahalanobis
  detector agrees on only 4. The seasonally adjusted view removes that bias,
  but with only two years each district-month has one comparison year, so a
  pattern that repeats in both years cannot be told apart from a seasonal one.
- The forecast models the annual cycle explicitly (Fourier terms), but
  with only ~2 yearly cycles the seasonal shape is estimated from very
  little history: averaged over cross-validation folds it does not beat the
  seasonal-naive baseline, and its 95% prediction intervals under-cover in
  the high season (63% and 76% in the June and July folds). Days 28–31 of
  every month have no records (~11% of days); they are left missing and
  excluded from scoring. Weekly seasonality showed no signal.
- Accident-driver results reflect **association**, not a causal mechanism.
  Fixed effects remove district-level and calendar-month confounding, but not
  anything that varies within a district-month, and with only 12 districts the
  district-clustered standard errors are too optimistic (the simulation check
  measures 11.8% false positives at a nominal 5%); with a t(11) correction the
  real result is IRR 0.84, 95% CI 0.67–1.06, p = 0.13. Many predictors are strongly collinear (|r| up to 0.97), so
  single-feature importances are unstable — hence the block analysis.
- The dataset, while realistic in structure, is a stand-in for genuine
  government/IoT telemetry (see `data/data_dictionary.md`); conclusions
  should be validated against real operational data before use in
  planning.

## Future Scope

- Multi-year data (and Prophet / LSTM comparisons) to pin down the annual
  seasonal shape, plus conformal or bootstrap intervals to fix the
  high-season under-coverage.
- Fuse official accident and road-quality registers, and look for a natural
  experiment (a road closure or policy change) for a difference-in-differences
  design, to move from association toward causal analysis.
- Validate the anomaly flags against a dated list of real incidents
  (landslides, road closures) and the indices against official arrival and
  accident statistics; seasonally adjust the anomaly features.
- Real-time streaming scoring of the clustering and anomaly-detection
  models on a live IoT feed.
- Geospatial hotspot mapping (e.g. kernel density estimation over
  latitude/longitude) as a complement to the district-level aggregates
  used here.
- A lightweight dashboard (e.g. Streamlit) over `data/processed/` for
  non-technical stakeholders.

## Repository Structure

```
himachal-tourism-analytics/
│
├── README.md
├── LICENSE
├── requirements.txt
├── environment.yml
├── .gitignore
├── CONTRIBUTING.md
│
├── data/
│   ├── raw/
│   │   └── himachal_tourism_100k.csv
│   ├── processed/                  # generated by src/pipeline.py
│   │   ├── cleaned_dataset.csv     (gitignored — regenerate locally)
│   │   ├── clustered_dataset.csv
│   │   ├── anomaly_dataset.csv     (gitignored — regenerate locally)
│   │   ├── forecast_results.csv
│   │   ├── forecast_cv_summary.csv
│   │   ├── forecast_cv_folds.csv
│   │   ├── forecast_holdout_comparison.csv
│   │   ├── accident_*.csv           (permutation, SHAP, fixed-effects, rank comparison)
│   │   ├── anomaly_*.csv            (stability, detector overlap, confidence tiers)
│   │   ├── index_*.csv              (effective weights, sensitivity, PCA, rank ranges)
│   │   ├── simulation_*.csv         (planted-effect recovery, power, anomaly recall)
│   │   ├── hypothesis_test_results.csv
│   │   ├── pipeline_summary.json
│   │   └── models/                 (gitignored — regenerate locally)
│   └── data_dictionary.md
│
├── dashboard/                      # Tableau workbook, its data, screenshots, prep script
│
├── notebooks/
│   └── Himachal_Tourism_Analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── exploratory_analysis.py
│   ├── clustering.py
│   ├── hotspot_detection.py
│   ├── driver_analysis.py
│   ├── anomaly_detection.py
│   ├── index_sensitivity.py
│   ├── simulation_check.py         # planted-effect simulation study (run separately)
│   ├── forecasting.py
│   ├── visualization.py
│   └── pipeline.py                 # end-to-end orchestration
│
├── reports/
│   └── Final_Report.pdf
│
├── images/
│   ├── dashboard.png
│   ├── tourist_flow.png
│   ├── seasonality.png
│   ├── top_districts.png
│   ├── heatmap.png
│   ├── vehicle_mix.png
│   ├── distribution_weather.png
│   ├── correlation_matrix.png
│   ├── clustering_k_selection.png
│   ├── cluster_sizes.png
│   ├── clustering.png
│   ├── anomaly_pca.png
│   ├── daily_demand_series.png
│   ├── forecast_vs_actual.png
│   ├── forecast_model_comparison.png
│   ├── accident_shap_summary.png
│   ├── accident_congestion_adjustment.png
│   ├── anomaly_stability.png
│   ├── index_weight_sensitivity.png
│   ├── simulation_power.png
│   └── accident_driver_importance.png
│
└── docs/
    ├── methodology.md
    └── research_report.md          # the study written up in seven research stages
```

## Installation

**Option A — pip**

```bash
git clone https://github.com/Rishi1106-Data/himachal-tourism-analytics.git
cd himachal-tourism-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Option B — conda**

```bash
git clone https://github.com/Rishi1106-Data/himachal-tourism-analytics.git
cd himachal-tourism-analytics
conda env create -f environment.yml
conda activate himachal-tourism-analytics
```

## Usage

**Run the full pipeline** (regenerates every file in `data/processed/`,
`data/processed/models/`, and `images/` from the raw CSV):

```bash
python -m src.pipeline
```

**Run the simulation check** (separate, ~5 minutes; needs the pipeline's
`clustered_dataset.csv`):

```bash
python -m src.simulation_check
```

**Explore interactively** via the notebook:

```bash
jupyter notebook notebooks/Himachal_Tourism_Analysis.ipynb
```

**Use individual modules** in your own scripts:

```python
from src import data_preprocessing as dp, feature_engineering as fe, clustering as clu

df_raw = dp.load_dataset()
df_clean = dp.clean_data(df_raw)
features = fe.build_panel(df_clean)

X_scaled, scaler = clu.scale_features(features)
kmeans, k_opt, inertias, sils = clu.select_k_and_fit(X_scaled)
```

## Contributing

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) for
the development setup, code-style guidelines, and PR process.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Rishiraj**
M.Sc. Data Science & Management — IIT Ropar & IIM Amritsar

