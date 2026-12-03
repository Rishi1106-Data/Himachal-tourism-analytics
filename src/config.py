"""
Central configuration for the Himachal Tourism Analytics pipeline.

All shared constants (paths, schema definitions, plausible value ranges,
feature lists, and reproducibility settings) live here so that every
module in `src/` and the analysis notebook draw from a single source
of truth.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "himachal_tourism_100k.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGES_DIR = PROJECT_ROOT / "images"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------
EXPECTED_SCHEMA = {
    "vehicle_id": "object", "timestamp": "datetime64[ns]", "district": "object",
    "latitude": "float", "longitude": "float", "vehicle_type": "object",
    "tourist_count": "int", "purpose": "object", "road_type": "object",
    "weather": "object", "speed_kmph": "float", "congestion_index": "float",
    "tourist_safety_risk": "float", "occupancy": "float", "month": "int",
    "weekend_flag": "int", "holiday_flag": "int", "event_type": "object",
    "gps_signal_strength": "int", "sensor_status": "object", "accident_flag": "int",
}

# Plausible physical ranges for numeric fields (inclusive), used for
# post-ingestion sanity checks.
PLAUSIBLE_RANGES = {
    "latitude": (30.0, 33.5), "longitude": (75.0, 79.5),
    "tourist_count": (0, 100), "speed_kmph": (0, 160),
    "congestion_index": (0, 100), "tourist_safety_risk": (0, 1),
    "occupancy": (0, 1), "month": (1, 12), "gps_signal_strength": (0, 100),
}

NUMERIC_FIELDS = ["tourist_count", "speed_kmph", "congestion_index",
                   "tourist_safety_risk", "occupancy", "gps_signal_strength"]

NUMERIC_COLS = ["latitude", "longitude", "tourist_count", "speed_kmph",
                 "congestion_index", "tourist_safety_risk", "occupancy",
                 "gps_signal_strength"]

CATEG_COLS = ["vehicle_type", "purpose", "road_type", "weather",
              "event_type", "sensor_status"]

DISTRICT_CANON = {
    "lahaul and spiti": "Lahaul & Spiti", "lahaul & spiti": "Lahaul & Spiti",
    "lahaul-spiti": "Lahaul & Spiti", "spiti": "Lahaul & Spiti",
}

BAD_WEATHER = {"Rain", "Fog", "Snow"}

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# --------------------------------------------------------------------------
# Feature groups used across clustering / anomaly detection / modelling
# --------------------------------------------------------------------------
CORR_VARS = ["Total_Tourists", "Avg_Speed", "Avg_Congestion", "Avg_Safety_Risk",
             "Accidents", "Avg_Occupancy", "Avg_GPS", "Mountain_Share",
             "Bad_Weather_Share", "Infrastructure_Index", "Tourist_Pressure_Index"]

CLUSTER_FEATURES = ["Total_Tourists", "Accidents", "Avg_Congestion",
                     "Avg_Safety_Risk", "Infrastructure_Index",
                     "Tourist_Pressure_Index", "Mountain_Share"]

RF_FEATURES = ["Total_Tourists", "Avg_Speed", "Avg_Congestion", "Avg_Safety_Risk",
               "Avg_GPS", "Mountain_Share", "Bad_Weather_Share", "Weekend_Share",
               "Tourist_Pressure_Index", "Infrastructure_Index"]

ALPHA = 0.05          # significance level for hypothesis tests
FORECAST_HORIZON = 60  # held-out test days for forecast evaluation
ISOLATION_CONTAMINATION = 0.05

# Forecasting: annual-seasonality model and rolling-origin cross-validation
ANNUAL_PERIOD = 365.25                  # days; period of the annual Fourier terms
FOURIER_K_CANDIDATES = (3, 4, 5, 6, 8)  # number of annual harmonics tried (CV-selected)
FORECAST_ERROR_ORDER = (1, 0, 1)        # ARMA(p, d, q) order of the regression errors
SEASONAL_NAIVE_LAG = 364                # days; a whole number of weeks (same weekday)
CV_STEP = 30                            # days between successive forecast origins
CV_MIN_TRAIN = 420                      # smallest training window (> 1 full year)

# Composite-index weights (each component is scaled to [0, 1] first).
# Order matches `feature_engineering.index_components()`.
INFRA_WEIGHTS = {"gps_signal": 0.40, "low_congestion": 0.25,
                 "sensor_continuity": 0.20, "low_mountain_share": 0.15}
PRESSURE_WEIGHTS = {"tourist_volume": 0.50, "congestion": 0.30, "occupancy": 0.20}

# Index weight-sensitivity analysis
SENSITIVITY_PERTURBATION = 0.20   # each weight is scaled by U(1 - p, 1 + p)
SENSITIVITY_DRAWS = 2000          # Monte-Carlo weight draws per index

# Anomaly-flag stability
ANOMALY_CONTAMINATIONS = (0.02, 0.05, 0.10)  # contamination levels swept
ANOMALY_N_SEEDS = 30                         # Isolation Forest seeds per level
ANOMALY_STABLE_THRESHOLD = 0.80              # share of seeds that must flag a cell
LOF_NEIGHBORS = 20                           # second detector: Local Outlier Factor

# Accident-driver analysis
DRIVER_CV_SPLITS = 6              # leave-districts-out folds (12 districts)
PERMUTATION_REPEATS = 20          # shuffles per feature per fold
CORRELATION_BLOCK_THRESHOLD = 0.70  # |r| above which features form one block
FE_COVARIATES = ["Avg_Congestion", "Bad_Weather_Share", "Weekend_Share", "Avg_Occupancy"]

# Plot styling applied wherever `visualization.set_style()` is called
PLOT_STYLE = {
    "figure.figsize": (11, 5), "figure.dpi": 110,
    "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.labelsize": 11, "font.size": 10,
}
