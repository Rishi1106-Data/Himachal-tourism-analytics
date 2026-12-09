# Research Report

## Tourist Vehicle Movement, Infrastructure Pressure and Road Safety in Himachal Pradesh

**Author:** Rishiraj Karn — M.Sc. Data Science & Management, IIT Ropar & IIM Amritsar\
**Faculty guide:** [Prof. Abhilasha Nanda](https://www.linkedin.com/in/abhilasha-nanda-191a7a32/), IIT Ropar (School of AIDE)\
**Status:** Working report (methodology prototype on a structured stand-in dataset)

> The research idea, problem framing and study design are the author's own.
> The study was proposed to, and approved by, Prof. Abhilasha Nanda at IIT
> Ropar (School of AIDE), who guides it, and is intended to lead to a research paper once it is run on official data
> (see [Path to a publishable paper](#path-to-a-publishable-paper)).

This report follows the seven stages of the business research process:

| Stage | What it produces | Section |
|---|---|---|
| 1. Problem identification | Research problem, objectives, research questions | [Stage 1](#stage-1--problem-identification) |
| 2. Information areas | The information needed for each question | [Stage 2](#stage-2--information-areas) |
| 3. Research design | The approach and logic used to answer each question | [Stage 3](#stage-3--research-design) |
| 4. Sampling design | Population, frame, unit of analysis, size | [Stage 4](#stage-4--sampling-design) |
| 5. Data collection | The data, its source and its quality checks | [Stage 5](#stage-5--data-collection) |
| 6. Data analysis & interpretation | Findings tied back to each question | [Stage 6](#stage-6--data-analysis--interpretation) |
| 7. Reporting & presentation | Decisions a manager can make | [Stage 7](#stage-7--reporting--presentation) |

The code, notebook and [`methodology.md`](methodology.md) carry the same stage
labels, so each part of this report can be traced to the code that produced it.
All numbers below come from `data/processed/` after running
`python -m src.pipeline`.

---

## Stage 1 — Problem identification

### Management concern

Tourism is central to Himachal Pradesh's economy, but the seasonal flow of
tourist vehicles also strains mountain roads, parking, and emergency services.
District administrations and the tourism and transport departments have to
decide **where and when to add capacity, and where to spend on road safety**,
usually with only annual tourist-arrival counts to go on.

### Research problem

The project addresses the need to understand:

- Which districts experience high tourist pressure?
- How does tourist demand change across months and seasons?
- Which areas experience greater accident and safety risks?
- What factors are associated with road accidents?
- How can tourism demand be forecast to improve planning?

**Output:** A defined research problem:

> *To analyse tourist vehicle movement, identify tourism-pressure hotspots,
> understand road-safety patterns and forecast tourist demand to support better
> tourism planning in Himachal Pradesh.*

Stated as a question for this study: can structured, checkpoint-style vehicle-movement data — the kind a state
department could collect from toll points, parking sensors and highway cameras —
tell planners where and when pressure builds, what is associated with accidents,
which periods are unusual, and how much demand to expect in the coming weeks?

### Research objectives and questions

| # | Research question | Objective |
|---|---|---|
| RQ1 | Where and when does tourist-vehicle pressure concentrate, and are the measures used to show it robust? | Identify distinct district-month pressure regimes and test whether the composite indices depend on their chosen weights. |
| RQ2 | Which observed conditions are associated with accidents, and do those associations hold once differences between districts and seasons are controlled for? | Rank accident correlates and test how far the ranking survives stricter models. |
| RQ3 | Which district-months are unusual enough to deserve review, and how far can those flags be trusted without an incident register? | Flag anomalies and grade them by confidence. |
| RQ4 | Can short-term daily demand be forecast accurately enough to support staffing and traffic decisions? | Build a seasonal forecast and compare it honestly with simple baselines. |

### Hypotheses (α = 0.05)

| | Hypothesis (H₁) | Test |
|---|---|---|
| H1 | Mean speed differs by road type | One-way ANOVA |
| H2 | Safety risk differs between weekends and weekdays | Welch's t-test |
| H3 | Accident occurrence is associated with weather | Chi-square test of independence |
| H4 | Congestion and safety risk are correlated | Pearson correlation |

---

## Stage 2 — Information areas

### What each information area covers

| Information area | What you wanted to understand |
|---|---|
| Tourist demand | Number of tourists and vehicle movements |
| Geographical distribution | Tourism patterns across 12 districts |
| Seasonality | Monthly and yearly tourism variations |
| Traffic congestion | Congestion levels and vehicle speed |
| Road safety | Accident occurrence and tourist safety risk |
| Weather and road conditions | Relationship with traffic and accidents |
| Infrastructure | Infrastructure indicators and tourism pressure |
| Forecasting | Future tourist demand |

### Information needed for each research question

| Research question | Information needed | Fields used |
|---|---|---|
| RQ1 | Volume, congestion, occupancy and connectivity by district and month | `tourist_count`, `congestion_index`, `occupancy`, `gps_signal_strength`, `sensor_status`, `road_type` |
| RQ2 | Accidents, with the road, weather, traffic and calendar conditions around them | `accident_flag`, `speed_kmph`, `congestion_index`, `tourist_safety_risk`, `weather`, `road_type`, `weekend_flag` |
| RQ3 | A profile of each district-month across all the indicators above | Panel indicators (Stage 5) |
| RQ4 | A daily count of vehicle movements over the full period | `timestamp` (aggregated to daily totals) |
| All | Place and time identifiers | `district`, `timestamp`, `month`, `latitude`, `longitude` |

The full field list, with valid ranges, is in
[`data/data_dictionary.md`](../data/data_dictionary.md).

---

## Stage 3 — Research design

The study is a **cross-sectional and longitudinal analysis of secondary data**:
records over 24 months for every district, aggregated to a district-month panel.

| Question | Design type | Logic |
|---|---|---|
| RQ1 | Exploratory + descriptive | Unsupervised clustering of the panel; composite indices with a sensitivity analysis on their weights |
| RQ2 | Descriptive / associational | Machine-learning importance on held-out districts, then Poisson regression with district and month fixed effects |
| RQ3 | Exploratory | Unsupervised anomaly detection, checked for stability and against two other detectors |
| RQ4 | Predictive | Time-series model tested on a 60-day holdout and with 9-fold rolling-origin cross-validation |
| H1–H4 | Descriptive (inferential tests) | Classical hypothesis tests on the trip-level data |

### Techniques selected for each objective

| Research objective | Technique selected |
|---|---|
| Understand tourist demand patterns | Exploratory Data Analysis (EDA) |
| Identify tourism-pressure groups | K-Means clustering |
| Identify unusual district-month patterns | Isolation Forest |
| Test differences across groups | ANOVA and Welch's t-test |
| Test relationships between variables | Chi-square and Pearson correlation |
| Forecast tourist demand | Time-series forecasting |
| Identify accident-related drivers | Random Forest regression |

**This is not a causal design.** There is no experiment and no natural
experiment, so RQ2 is answered as association. Fixed effects remove differences
that are constant within a district or a calendar month, but not confounders that
vary within a district-month. A causal follow-up is listed under
[Path to a publishable paper](#path-to-a-publishable-paper).

---

## Stage 4 — Sampling design

| Element | Choice in this study |
|---|---|
| Target population | All tourist-vehicle movements on Himachal Pradesh's road network |
| Sampling frame | The 100,000 checkpoint records in `data/raw/himachal_tourism_100k.csv` |
| Coverage | All 12 districts, 1 January 2023 – 27 December 2024 |
| Selection method | Full use of the frame (no further sampling) |
| Observation unit | One vehicle passing one checkpoint |
| Unit of analysis | District × year × month (12 × 2 × 12 = **288 cells**) for RQ1–RQ3; day for RQ4 (727 calendar days; see the coverage note in Stage 5) |

**Why district-month.** Planning decisions — staffing, budgets, safety audits —
are made per district per season, not per vehicle, so the trip records are
aggregated to that level.

**Limit.** The frame is a structured stand-in (Stage 5), not a probability
sample of real traffic. Results describe this dataset. They show that the method
works and what it can find; they do not yet describe real traffic in Himachal.

---

## Stage 5 — Data collection

**Source.** Secondary data: a structured, IoT-checkpoint-style dataset (21
columns) built to match the shape of real vehicle telemetry — GPS pings,
congestion sensors and weather feeds. Vehicle identifiers are synthetic and do
not match real number plates. This is stated openly because it sets the main
limit on what the findings can claim.

**Variables collected.** The project uses a structured CSV dataset containing
vehicle-movement information. The variables include:

- Vehicle ID and timestamp.
- District, latitude and longitude.
- Vehicle type and tourist count.
- Road type and weather.
- Vehicle speed and congestion index.
- Tourist safety risk and occupancy.
- Weekend and holiday indicators.
- GPS signal strength and sensor status.
- Accident flag.

**Quality checks before analysis** (`src/data_preprocessing.py`):

1. Schema and range validation for every column.
2. Missing values per column (none in the current extract; median/mode
   imputation is kept for future extracts).
3. Exact duplicates and duplicates on `(vehicle_id, timestamp)`.
4. Outliers by Tukey's IQR rule on the six continuous fields; speed and
   congestion are clipped to the fences rather than dropped.
5. District-name spelling made consistent.

**Coverage gap.** Records exist on 648 of the 727 calendar days: every month
stops at the 27th, so days 28–31 have no data. Monthly panel totals therefore
cover 27 days per month, which is the same for every district and does not bias
comparisons between them. For the daily forecast (RQ4), the missing days (about
11% of the calendar) are **left missing** rather than filled in: the forecasting
model handles gaps directly, and every error figure is computed on observed days
only. An earlier version interpolated them, which leaked a little test-period
data into training (see "What was revised").

**From records to the panel** (`src/feature_engineering.py`). The cleaned
records are aggregated to the 288-cell panel with volume, speed, congestion,
safety and weather indicators, an accident rate per 1,000 trips, and two
fixed-weight composite indices:

- `Infrastructure_Index = 100 × (0.40·GPS + 0.25·(1−congestion) + 0.20·(1−intermittent sensors) + 0.15·(1−mountain-road share))`
- `Tourist_Pressure_Index = 100 × (0.50·tourist volume + 0.30·congestion + 0.20·occupancy)`

---

## Stage 6 — Data analysis & interpretation

### Hypothesis tests

With 100,000 trips, almost any difference reaches p < 0.05, so p-values alone
say little. Each test therefore also reports:

- an **effect size** (η², Cohen's d, Cramér's V, r) with a small / medium /
  large label;
- a **cluster-robust p-value**: trips in the same district and month share
  traffic, weather and calendar conditions, so they are not independent;
  standard errors are clustered by district-month;
- a **Holm correction** across the four tests, to control the chance of a
  false positive when several tests are run together.

A hypothesis is counted as supported only if it survives both corrections.

| | Result | Effect size | p (cluster-robust, Holm) | Decision |
|---|---|---|---|---|
| H1 speed ~ road type | F = 5318.7 | η² = 0.096 (medium) | < 0.001 | Supported |
| H2 safety risk ~ weekend | t = −1.24 | d = −0.009 (negligible) | 0.27 | **Not supported** — weekends are not riskier |
| H3 accidents ~ weather | χ² = 95.5 (df 4) | V = 0.031 (negligible) | < 0.001 | Supported; see note |
| H4 congestion ~ safety risk | r = 0.41 | r = 0.41 (medium) | < 0.001 | Supported (moderate) |

**Note on H3.** Cramér's V is tiny because accidents are rare (about 0.6% of
trips), not because weather does not matter. Accidents per 1,000 trips are
11.0 in fog and 9.8 in rain, against 4.6 in clear weather — roughly 2.1–2.4
times higher. Snow has only 126 trips, which breaks the chi-square rule that
every expected count should be at least 5; merging Snow into Fog gives the
same conclusion (χ² = 95.3, p < 0.001).

### RQ1 — Where and when pressure concentrates

- K-Means finds **three regimes** (silhouette = 0.49): a *low-volume / low-strain
  zone* (160 district-months), an *elevated-accident corridor* (92) and a
  *high-pressure tourism hotspot* (36).

| Segment | District-months | Avg tourists / month | Avg congestion | Accidents per 1,000 trips | Avg speed (km/h) | Typical members |
|---|---|---|---|---|---|---|
| **High-pressure tourism hotspot** | 36 | 3,738 | 93.9 (highest) | 5.3 | 39.7 | Summer months (mostly June and May) in Bilaspur, Mandi, Sirmaur, Shimla, Solan and Kullu |
| **Elevated-accident corridor** | 92 | 1,742 | 77.6 | **12.4 (highest)** | 33.3 (slowest) | Nearly every month of the mountain districts Kinnaur, Lahaul & Spiti, Chamba and Kullu (65% mountain roads) |
| **Low-volume / low-strain zone** | 160 | 1,553 | 56.8 (lowest) | 3.1 (lowest) | 51.2 | Off-season months in the lower-hill districts Kangra, Hamirpur, Una, Shimla and Solan |

Segments group **district-months**, not districts, so one district can sit in
different segments in different months (e.g. Kullu in a busy June versus a quiet
February).

- Demand peaks in **June**. **Kullu** carries the highest tourist volume;
  **Kinnaur** has the highest accident rate per 1,000 trips.
- **Robustness of the indices.** Changing any weight by ±20%, alone or all
  together over 2,000 random draws, never changes the Infrastructure ranking.
  The Pressure ranking keeps the same top 3 in every draw, and no district moves
  more than 5 places. Weighting by the first principal component gives the same
  top 3 (district Spearman ρ = 1.00 and 0.90).
- One weight does almost nothing: `sensor_continuity` has a nominal weight of
  20% but only about 2% of the real influence, because it barely varies.

**Interpretation.** Pressure is concentrated in a few districts in summer, and
that picture does not depend on the chosen weights. Robust to the weights is not
the same as *correct*: the indices still need checking against official records.

### RQ2 — What is associated with accidents

- A Random Forest explains about half the variation in accidents on districts it
  has not seen (held-out R² = 0.49).
- The first-pass ranking puts **congestion first**, and permutation importance on
  held-out districts agrees. SHAP puts **speed first** and congestion third. The
  ranking depends on the method because the predictors are strongly correlated
  (|r| up to 0.97). Shuffled as correlated groups, the speed group matters most,
  then the congestion group.
- Poisson regression with trips as exposure (rate ratio for one standard
  deviation more congestion):

| Model | Rate ratio | 95% CI |
|---|---|---|
| Congestion only | 1.38 | 1.22 – 1.56 |
| + weather, weekend, occupancy | 1.28 | 1.20 – 1.37 |
| + district fixed effects | 1.10 | 1.02 – 1.18 |
| + district and month fixed effects | **0.84** | 0.68 – 1.03 |

**Interpretation.** Congested districts and congested seasons have more
accidents, but within the same district and month, more congestion is not
reliably linked to more accidents. The headline "congestion drives accidents"
is mostly a difference *between* places and seasons. For safety spending, this
points to targeting places and seasons, not congestion alone.

### RQ3 — Unusual district-months

- Isolation Forest flags **15** district-months (5.2%). Refitted over 30 random
  seeds, **12** of them are flagged in at least 80% of runs.
- With Local Outlier Factor and a robust Mahalanobis distance as second
  opinions, the 15 flags split into **11 high**, 1 medium and 3 low confidence.
- All 11 high-confidence flags are **June or February** months — seasonal peaks
  and troughs, for example Kullu and Lahaul & Spiti in June 2023 and 2024.

| Confidence | District-months flagged |
|---|---|
| **High (11)** — flagged in almost every one of 30 runs and by a second detector | **June:** Kullu 2023 & 2024, Mandi 2023, Lahaul & Spiti 2023 & 2024, Kinnaur 2024, Shimla 2024. **February:** Solan 2023, Chamba 2024, Kullu 2024, Lahaul & Spiti 2024 |
| **Medium (1)** — stable, but no second detector agrees | Hamirpur Feb 2023 |
| **Low (3)** — flagged in under 35% of runs | Lahaul & Spiti Sep 2023, Dec 2023 and Dec 2024 |

These flags answer "which months are most extreme?", so they mostly pick out
the seasonal peaks and troughs. To ask instead "which months broke the usual
pattern?", the detection was repeated after **seasonal adjustment**: each
feature had its district's usual level and its calendar month's usual level
removed.

| View | Flags | High confidence | Flags in Feb or Jun | Calendar months covered |
|---|---|---|---|---|
| Raw features | 15 | 11 | 80% | 4 |
| Seasonally adjusted | 15 | 10 | 20% | 7 |

- Only 2 cells appear in both lists (Chamba Feb 2024, Solan Feb 2023).
- The 10 high-confidence adjusted flags include Bilaspur Nov 2023, Chamba Aug
  2024, Hamirpur Jan 2024, Lahaul & Spiti Oct 2023 and Sirmaur Nov 2024.
- Lahaul & Spiti in March is flagged in **both** years, so it is more likely a
  district-specific seasonal pattern than a one-off event. The other 8
  high-confidence flags are one-off.

**Interpretation.** The raw flags are stable but mostly seasonal extremes. The
seasonally adjusted flags are the better list for spotting months that need an
explanation. Both are review lists, not evidence of incidents.

### RQ4 — Short-term demand forecasting

All scores below use observed days only (days 28–31 of each month have no
records and are left missing).

| Model | Holdout MAPE (60 days) | Rolling-CV MAE (9 folds) |
|---|---|---|
| Fourier-SARIMAX (annual terms + ARMA errors) | 13.4% | 187.6 |
| Seasonal naive (same day last year) | 15.8% | **163.6** |
| Blend of SARIMAX and seasonal naive | **13.2%** | 165.9 |
| Earlier ARIMA (no annual cycle) | 16.8% | 401.8 |

**Interpretation.** Demand is forecastable to roughly 13% error on the holdout,
and modelling the annual cycle cuts the earlier ARIMA's error by about half in
cross-validation. The SARIMAX is the most accurate model in a typical window
(lowest median error), but averaged over all windows it does **not** beat the
simple "same day last year" baseline. It misses badly in the June and July
windows (31% and 35% error), where two years of history are too little to pin
down the peak, and its 95% intervals cover only 63% and 76% of days there. The
blend of the two is the safest choice for planning.

### Does the method find what it should? (simulation check)

Because the data is a stand-in, its findings cannot be checked against reality,
but the **method** can be. Data shaped exactly like the real panel was simulated
with a congestion effect of **known size** planted in it, and the same
fixed-effects model was re-run 500 times per scenario.

| Planted within-district effect (IRR per SD) | 1.0 (none) | 1.1 | 1.2 | 1.3 | 1.5 |
|---|---|---|---|---|---|
| Mean estimate | 1.005 | 1.110 | 1.201 | 1.300 | 1.497 |
| Detected (p < 0.05, clustered SE + t(11)) | 8.0% | 20.2% | 49.8% | 77.2% | 98.6% |
| 95% interval contains the truth | 92.0% | 92.4% | 94.6% | 95.0% | 92.6% |

1. **Unbiased.** The model recovers the planted effect to within 1% every time.
2. **Few clusters make p-values too optimistic.** With only 12 districts, the
   usual clustered p-values find a non-existent effect 11.8% of the time
   (should be 5%). A t-distribution correction with 11 degrees of freedom
   reduces this to 8%; a wild cluster bootstrap is the stronger fix for a
   paper. With the correction, the real result is IRR 0.84 (95% CI 0.67–1.06,
   p = 0.13) — the same conclusion.
3. **Between versus within.** When congestion is linked to accidents only
   across districts and seasons, the pooled model reports an effect in every
   simulation (mean IRR 2.58), and the fixed-effects model correctly reports
   none (0.997). This supports the reading of the real RQ2 result.
4. **Power and sample size.** Two years can detect only large effects (1.3 per
   SD found 77% of the time). Reaching 80% power for an effect of 1.2 needs
   about 4–6 years of data (75% at 4 years, 91% at 6). This sets the minimum
   size of the real dataset to request.
5. **Anomalies.** When ten unusual months were inserted at random, the
   seasonally adjusted detector found 61% of 3-SD anomalies and 83% of 4-SD
   anomalies, against 39% and 55% for the raw detector.

**Interpretation.** The method behaves as it should, but two years of data from
12 districts is too little to detect small within-district effects, and the
p-values need a small-sample correction.

### What was revised during the study, and why

The stages above read as a straight line, but the analysis was improved in
rounds as checks exposed weak points:

1. **Forecast.** The first ARIMA ignored the annual cycle and lost badly to a
   seasonal-naive baseline in rolling cross-validation. It was replaced by the
   Fourier-SARIMAX.
2. **Accident drivers.** The first ranking used in-sample Random-Forest
   importance only. Held-out permutation, SHAP, correlation blocks and fixed-
   effects regression were added, and the conclusion was softened.
3. **Anomalies.** A single-seed flag list was replaced by stability checks and
   confidence tiers.
4. **Indices.** Weight sensitivity and a PCA cross-check were added after the
   fixed weights were questioned.
5. **Hypothesis tests.** The first version reported only p-values on 100,000
   trips treated as independent. Effect sizes, district-month clustered
   p-values, a Holm correction and a chi-square sensitivity check were added.
   All four decisions stayed the same, but H3 is now described by its relative
   size rather than its p-value.
6. **Seasonal adjustment of anomalies.** The raw anomaly flags were mostly June
   and February. A seasonally adjusted view was added, which finds a largely
   different set of months; both views are kept.
7. **Missing days in the forecast.** Days 28–31 were first filled by
   interpolating the whole series before splitting it. When a training window
   ended on a missing day (6 of 9 folds and the holdout), its last value was
   partly built from the first test day — a small look-ahead leak. The days are
   now left missing and scoring uses observed days only. The model's holdout
   error barely changed (12.9% → 13.4%), but the simple baselines lost their
   unfair advantage, and the SARIMAX now falls slightly behind the seasonal-
   naive baseline in cross-validation instead of tying it.
8. **Simulation check.** A planted-effect simulation was added to test the
   method itself. It showed that clustered p-values with 12 districts are too
   optimistic, so a small-sample correction is now reported.

---

## Stage 7 — Reporting & presentation

### Answers to the research questions

| Question | Short answer |
|---|---|
| RQ1 | Yes — three clear regimes; pressure is concentrated in a few districts (led by Kullu) in summer, and this is robust to the index weights. |
| RQ2 | Accidents are associated with congestion and speed across districts and seasons, but not reliably within a district-month. |
| RQ3 | Raw view: 11 high-confidence flags, all seasonal extremes. Seasonally adjusted view: 10 high-confidence months that broke their district's usual pattern, 8 of them one-off. |
| RQ4 | Yes, to about 13% error on the holdout; across windows, no better than last year's same day, but far better than ignoring seasonality. Use the blend. |

### Decision for the manager

| Finding | Decision it supports | Who decides | Confidence |
|---|---|---|---|
| Demand peaks in June and concentrates in a few districts (hotspot segment: mostly May–June in Kullu, Shimla, Mandi, Bilaspur, Sirmaur, Solan); Kullu carries the highest volume | Schedule extra traffic staff, parking and sanitation for those districts in May–July rather than spreading them evenly | District administration, tourism department | High (consistent across all checks) |
| The mountain corridor (Kinnaur, Lahaul & Spiti, Chamba, Kullu) has 12.4 accidents per 1,000 trips, about 4× the low-strain zone, in nearly every month; Kinnaur has the highest rate | Prioritise these districts for year-round road-safety audits and spending, starting with Kinnaur | Public Works Department, traffic police | Medium (one dataset) |
| The congestion–accident link is between places and seasons, not within a district-month | Target safety spending by district and season; do not treat congestion relief alone as an accident fix | Transport and road-safety planners | Medium (association only) |
| Weekends are not riskier than weekdays (H2) | No case for weekend-only safety measures | Traffic police | Medium |
| Accidents are about 2.1–2.4× more frequent in fog and rain than in clear weather (H3) | Tie safety alerts, patrols and speed advisories to weather forecasts | Disaster management, traffic police | Medium |
| 10 high-confidence months that broke their district's usual pattern (seasonally adjusted) | Use as a monthly review list; check each against incident logs before acting | District control rooms | Medium (no incident register yet) |
| Daily demand forecastable to ~13% error; the blend with "same day last year" is the safest | Use the blend for weekly staff rosters; add a safety margin in June–July, when errors are largest | Tourism and transport departments | Medium (2 years of history) |
| `sensor_continuity` adds almost nothing to the infrastructure index | Revise the index or improve that sensor data before using it for budgets | Analytics team | High |
| Two years from 12 districts can detect only large effects (simulation check) | Request at least 4–6 years of official data before drawing finer conclusions | Analytics team, with the tourism and transport departments | High |

### Validity and reliability

| | Assessment |
|---|---|
| Internal validity | Limited for RQ2: association only; fixed effects remove district and month confounding, not within-cell confounding. The simulation check confirms the model separates between- from within-district links and is unbiased. |
| External validity | Low until re-run on official data; the dataset is a structured stand-in. |
| Construct validity | Indices are transparent and robust to weights, but not yet checked against audited infrastructure records. |
| Reliability | High: fixed random seeds, a single pipeline command, and stability checks across 30 seeds for the anomaly flags. Statistical conclusion validity is weaker: with 12 districts, uncorrected clustered p-values are too optimistic (11.8% false positives in simulation). |

### Limitations

1. The data is a structured stand-in, not official telemetry.
2. Two years of history limits the forecast and the seasonal adjustment (each
   district-month has only one comparison year), and days 28–31 of each month
   have no records.
3. No incident register is available to validate anomaly flags.
4. With 12 districts, clustered standard errors are too small; the simulation
   check measures this and a t(11) correction is reported.

---

## Path to a publishable paper

The current study is a working method. To turn it into a paper, the following
are needed:

1. **Real data, covering at least 4–6 years.** Sources: official
   tourist-arrival statistics from the state tourism department, road-accident
   records from the state police or transport department, and, if possible,
   toll or parking-sensor counts. The simulation check shows that two years
   from 12 districts can detect only large effects; more years also improve
   the seasonal adjustment and the forecast's summer peak.
2. **Literature review.** Place the study against existing work on tourism
   demand forecasting, road safety in mountain regions and composite-index
   construction. This report does not yet include one.
3. **Pre-stated analysis plan.** Fix the research questions, hypotheses and
   models (as in Stages 1–3) before running them on the real data.
4. **Inference with few clusters.** Report wild cluster bootstrap p-values
   for the fixed-effects model, since the simulation check shows ordinary
   clustered p-values are too optimistic with 12 districts.
5. **Validation.** Check the anomaly flags against a dated incident list, and
   the indices against official infrastructure records.
6. **Causal follow-up.** Look for a natural experiment — a road closure, a new
   bypass or a policy change — to support a difference-in-differences design for
   RQ2.

---

*Code and results: see the [README](../README.md), [`methodology.md`](methodology.md)
and [`notebooks/Himachal_Tourism_Analysis.ipynb`](../notebooks/Himachal_Tourism_Analysis.ipynb).*
