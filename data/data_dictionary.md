# Data Dictionary

**File:** `data/raw/himachal_tourism_100k.csv`
**Grain:** one row per simulated tourist-vehicle sensor/checkpoint record.
**Rows:** 100,000 · **Columns:** 21 · **Period:** 2023-01-01 to 2024-12-27
**Coverage:** 12 districts of Himachal Pradesh

> **Provenance note.** This is a structured, IoT-checkpoint-style dataset
> designed to emulate the shape and statistical texture of real
> vehicle-movement telemetry (GPS pings, congestion sensors, weather feeds)
> for the purpose of academic analysis. It is used here as a stand-in for
> the kind of movement data a district tourism/traffic authority would
> collect from toll points, parking sensors, and highway cameras. All
> vehicle identifiers are synthetic and do not correspond to real license
> plates.

| Column | Type | Description | Observed / plausible range |
|---|---|---|---|
| `vehicle_id` | string | Pseudonymous vehicle identifier, formatted like an HP-series registration (`HP##-#####`). Synthetic — not a real license plate. | — |
| `timestamp` | datetime | Date and time the record was logged. | 2023-01-01 → 2024-12-27 |
| `district` | categorical | One of the 12 districts of Himachal Pradesh. | Bilaspur, Chamba, Hamirpur, Kangra, Kinnaur, Kullu, Lahaul & Spiti, Mandi, Shimla, Sirmaur, Solan, Una |
| `latitude` | float | Latitude of the record (decimal degrees). | 30.0 – 33.5 |
| `longitude` | float | Longitude of the record (decimal degrees). | 75.0 – 79.5 |
| `vehicle_type` | categorical | Vehicle category. | Bike, Car, SUV, Taxi, and similar |
| `tourist_count` | integer | Number of tourists associated with the vehicle record. | 0 – 100 |
| `purpose` | categorical | Stated purpose of travel. | Adventure, Business, Family, Leisure, Religious |
| `road_type` | categorical | Road classification at the record location. | Highway, Mountain Road, Urban |
| `weather` | categorical | Weather condition at the time of the record. | Clear, Cloudy, Rain, Fog, Snow |
| `speed_kmph` | float | Recorded vehicle speed. | 0 – 160 (winsorised to IQR fences in `df_clean`) |
| `congestion_index` | float | Composite congestion score at the record location/time. | 0 – 100 (winsorised to IQR fences in `df_clean`) |
| `tourist_safety_risk` | float | Composite safety-risk score for the record. | 0 – 1 |
| `occupancy` | float | Vehicle occupancy ratio (passengers / rated capacity). | 0 – 1 |
| `month` | integer | Calendar month, derived/validated from `timestamp`. | 1 – 12 |
| `weekend_flag` | integer (0/1) | 1 if the record falls on a Saturday/Sunday. | {0, 1} |
| `holiday_flag` | integer (0/1) | 1 if the record falls on a public holiday. | {0, 1} |
| `event_type` | categorical | Checkpoint event type. | Entry, Exit, Parking, Fuel Stop, Tourist Spot Arrival |
| `gps_signal_strength` | integer | GPS signal quality at the record location. | 0 – 100 |
| `sensor_status` | categorical | Health status of the reporting sensor. | Active, Intermittent |
| `accident_flag` | integer (0/1) | 1 if an accident was recorded against this vehicle event. | {0, 1} |

## Derived fields (created by `src/data_preprocessing.py` and `src/feature_engineering.py`)

| Field | Produced by | Description |
|---|---|---|
| `year` | `clean_data()` | Calendar year extracted from `timestamp`. |
| District-standardised `district` | `clean_data()` | Free-text district spellings (e.g. "Lahaul and Spiti", "spiti") canonicalised to a single label. |
| `Trip_Records`, `Unique_Vehicles`, `Total_Tourists`, `Avg_*`, `Accidents`, … | `build_panel()` | District x Year x Month aggregates used as the unit of analysis for clustering, anomaly detection, and driver analysis. |
| `Infrastructure_Index` | `build_panel()` | Composite 0–100 index built from observed GPS strength, congestion, sensor intermittency, and mountain-road share. Higher = better-served infrastructure. **Not an official government index** — a transparent, formula-defined proxy. |
| `Tourist_Pressure_Index` | `build_panel()` | Composite 0–100 index built from observed tourist volume, congestion, and occupancy. Higher = greater tourism pressure on the district-month. |
| `Accident_Rate_per1k` | `build_panel()` | Accidents normalised per 1,000 trip records, for fair cross-district comparison. |
| `Cluster`, `Cluster_Label` | `src/clustering.py` | K-Means segment ID and its auto-generated business-readable name. |
| `Anomaly`, `Anomaly_Score`, `Isolation_Raw` | `src/anomaly_detection.py` | Isolation Forest anomaly flag and raw decision score for each district-month. |

## Data quality notes

* No missing values were found in the raw extract at the time of analysis; the cleaning pipeline nonetheless includes a median/mode imputation step for robustness against future extracts.
* `speed_kmph` and `congestion_index` contain a small number of IQR-rule outliers (≈0.3% of rows) which are winsorised (clipped to the Tukey fences), not dropped, to preserve sample size.
* District names in the raw extract contain minor spelling variants (e.g. `"lahaul and spiti"`, `"Spiti"`) which are canonicalised during cleaning — see `DISTRICT_CANON` in `src/config.py`.
