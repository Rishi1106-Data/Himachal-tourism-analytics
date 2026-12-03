<div align="center">

# 🏔️ Himachal Tourism Analytics

### Data-Driven Analysis of Tourist Vehicle Movement for Tourism Planning & Public Safety in Himachal Pradesh

*An end-to-end analytics pipeline — cleaning, statistical inference, unsupervised segmentation, anomaly detection, and time-series forecasting — applied to 100,000 tourist-vehicle movement records across 12 districts.*

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-SARIMAX-8A2BE2)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: PEP8](https://img.shields.io/badge/code%20style-PEP8-000000.svg)](https://peps.python.org/pep-0008/)
[![Status](https://img.shields.io/badge/status-active-success.svg)]()

<img src="images/dashboard.png" alt="Himachal Tourism Analytics summary dashboard" width="850">

</div>

---

## Table of Contents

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
driver analysis (Random Forest) → business and research insights.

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
- [x] Run four pre-registered hypothesis tests at α = 0.05.
- [x] Segment district-months into tourism-pressure regimes via K-Means,
      validated with silhouette / Davies–Bouldin / Calinski–Harabasz.
- [x] Detect anomalous district-months with Isolation Forest.
- [x] Forecast daily demand with a seasonal model (annual Fourier terms +
      ARMA errors), report MAE / RMSE / MAPE on a genuine 60-day holdout,
      and compare it with naive, seasonal-naive and the earlier ARIMA using
      9-fold rolling-origin cross-validation.
- [x] Rank observed accident correlates with a Random-Forest regressor.
- [x] Package everything as a tested, reproducible, documented repository.

## Novelty

- **Transparent composite indices, not black-box scores.** The
  `Infrastructure_Index` and `Tourist_Pressure_Index` are fixed-weight
  formulas over *observed* signals only — every input and weight is
  documented in [`docs/methodology.md`](docs/methodology.md), so nothing
  is a fabricated or fitted target.
- **Cluster labels that mean something to a planner.** Rather than
  reporting opaque cluster IDs, clusters are auto-named from the ranking
  of their pressure/accident indicators (e.g. *"High-pressure tourism
  hotspot"*, *"Elevated-accident corridor"*).
- **Honest evaluation.** The hypothesis-testing section reports a
  **non-significant result** (H2) rather than only significant ones, and
  the forecast is benchmarked against naive baselines in rolling
  cross-validation — where it only *ties* the seasonal-naive baseline —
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
[`docs/methodology.md`](docs/methodology.md). Summary:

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
        ├──▶ Isolation Forest anomaly detection
        ├──▶ Daily-series seasonal forecasting (60-day holdout + rolling CV)
        └──▶ Random-Forest accident-driver ranking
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
    E --> G["anomaly_detection.py<br/>Isolation Forest"]
    B --> H["forecasting.py<br/>daily series + seasonal SARIMAX + CV"]
    D & E & F & G & H --> I["visualization.py<br/>shared styling + figure export"]
    I --> J["images/*.png"]
    E & F & G & H --> K["pipeline.py<br/>orchestration"]
    K --> L["data/processed/*.csv<br/>+ models/*.pkl"]
    subgraph Notebook
      M["notebooks/Himachal_Tourism_Analysis.ipynb<br/>narration + figures + insights"]
    end
    B & C & D & E & F & G & H --> M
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
| Statistics | SciPy (ANOVA, t-tests, χ², Pearson r) |
| Machine learning | scikit-learn (KMeans, IsolationForest, RandomForestRegressor, PCA, StandardScaler) |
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
map, and Random-Forest accident-driver importance) are in
[`images/`](images/) and rendered inline in the notebook.

## Business Insights

Generated directly from the most recent pipeline run
(`data/processed/pipeline_summary.json`):

- **Demand peaks in June** — capacity, staffing, and traffic management
  should scale up ahead of the summer surge.
- **Kullu carries the highest tourist volume** — a priority for parking,
  sanitation, and crowd-flow investment.
- **Kinnaur has the highest accident rate per 1,000 trips** — a candidate
  for targeted road-safety spending.
- **Average congestion is the strongest observed accident correlate** in
  the Random-Forest ranking — congestion management is a safety lever, not
  only a convenience one.
- Short-term demand is forecastable to **~13% MAPE on the final 60-day
  holdout** (**~17–19% averaged over 9 rolling windows**), enough to inform —
  though not fully automate — rostering of transport and safety resources.
- **15 anomalous district-months** (≈5.2% of the panel) were flagged for
  manual operational review.

## Results

| Component | Headline metric |
|---|---|
| Data cleaning | 100,000 rows validated · 0 duplicates found · 263 extreme speed/congestion values winsorised |
| Hypothesis testing | 3 of 4 tests significant at α = 0.05 (see table below) — reported honestly, including the non-significant one |
| Clustering | k = 3 selected by silhouette · **silhouette = 0.487** · PC1+PC2 explain ~87% of variance |
| Anomaly detection | 15 / 288 district-months flagged (5.2%), consistent with the 5% contamination prior |
| Forecasting | Fourier-SARIMAX (K = 8 annual harmonics, ARMA(1,1) errors) · **MAE = 102.7** · **RMSE = 132.1** · **MAPE = 12.9%** on a 60-day holdout (previous ARIMA(0,1,1): MAE 122.4, MAPE 16.0%) · 95% interval covered 93% of holdout days |
| Driver analysis | `Avg_Congestion` ranks as the top observed correlate of district-month accident counts |

**Forecast model comparison** (`data/processed/forecast_cv_summary.csv`) —
9 expanding-window folds, each forecasting 60 days ahead (lower is better):

| Model | CV MAE | CV MAPE (%) | 60-day holdout MAPE (%) |
|---|---|---|---|
| Blend (SARIMAX + seasonal naive) | **155.5** | **17.0** | 13.1 |
| Seasonal naive (same weekday, 364 days ago) | 165.0 | 17.5 | 15.5 |
| **Fourier-SARIMAX (K = 8)** | 165.2 | 18.6 | **12.9** |
| Naive (last value) | 277.3 | 35.7 | 16.1 |
| ARIMA, AIC grid (previous model) | 308.2 | 39.9 | 16.0 |

What this says, honestly: the earlier ARIMA was no better than repeating the
last value, and the seasonal model cuts cross-validated error by ~46%. But
with only two years of data it merely *ties* the simple seasonal-naive
baseline across folds; the two are best used together (the blend). Weekly
seasonality was tested and gave no benefit — day-of-week averages are flat.
The model's 95% prediction intervals covered ~90% of days on average across
folds (78–80% in two summer folds), i.e. they are somewhat over-confident
in the high season.

**Hypothesis-testing detail** (α = 0.05, from `data/processed/hypothesis_test_results.csv`):

| Test | Statistic | p-value | Significant? |
|---|---|---|---|
| H1 — ANOVA: speed ~ road type | F = 5318.7 | < 0.001 | ✅ Yes |
| H2 — Welch t: safety risk, weekend vs weekday | t = −1.24 | 0.215 | ❌ No |
| H3 — χ²: accident ~ weather | χ² = 95.5, dof = 4 | < 0.001 | ✅ Yes |
| H4 — Pearson r: congestion ~ safety risk | r = 0.410 | < 0.001 | ✅ Yes |

H2 not reaching significance is reported as-is — weekend/weekday timing
alone does not explain safety-risk differences in this dataset; congestion
and weather-linked factors (H3, H4) are the stronger signals.

## Business Value by Stakeholder

The analysis surfaces *decision-relevant signals*, not operational
software — each stakeholder below would still need to validate findings
against their own systems before acting.

| Stakeholder | How this analysis could help |
|---|---|
| **State Tourism Department** | Seasonal demand curve and district ranking to prioritise infrastructure and marketing spend. |
| **Traffic Police** | District-level accident-rate ranking and congestion as the top observed accident correlate, to target enforcement and driver advisories. |
| **Hotels & Homestays** | Seasonality curve to plan staffing, pricing, and inventory around the June peak and shoulder months. |
| **Restaurants & Local Vendors** | District-level demand ranking to time inventory and staffing near high-traffic areas. |
| **Travel Agencies** | Cluster labels (e.g. high-pressure vs low-strain districts) to set expectations and package itineraries. |
| **Emergency Services** | Anomalous district-month flags and accident hotspots to inform readiness positioning. |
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

- Composite indices are fixed-weight formulas over observed proxies, not
  audited ground-truth infrastructure data.
- Anomaly detection is unsupervised; there is no verified incident
  register to compute precision/recall against.
- The forecast now models the annual cycle explicitly (Fourier terms), but
  with only ~2 yearly cycles the seasonal shape is estimated from very
  little history: it ties the seasonal-naive baseline in cross-validation,
  and its 95% prediction intervals under-cover in the high season
  (≈78–80% in two summer folds). Weekly seasonality showed no signal.
- Random-Forest feature importance reflects **association**, not a
  causal mechanism.
- The dataset, while realistic in structure, is a stand-in for genuine
  government/IoT telemetry (see `data/data_dictionary.md`); conclusions
  should be validated against real operational data before use in
  planning.

## Future Scope

- Multi-year data (and Prophet / LSTM comparisons) to pin down the annual
  seasonal shape, plus conformal or bootstrap intervals to fix the
  high-season under-coverage.
- Fuse official accident and road-quality registers to move from
  association (Random Forest) toward causal or quasi-experimental
  analysis.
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
│   │   ├── hypothesis_test_results.csv
│   │   ├── pipeline_summary.json
│   │   └── models/                 (gitignored — regenerate locally)
│   └── data_dictionary.md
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
│   ├── anomaly_detection.py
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
│   └── accident_driver_importance.png
│
└── docs/
    └── methodology.md
```

## Installation

**Option A — pip**

```bash
git clone https://github.com/<your-username>/himachal-tourism-analytics.git
cd himachal-tourism-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Option B — conda**

```bash
git clone https://github.com/<your-username>/himachal-tourism-analytics.git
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

