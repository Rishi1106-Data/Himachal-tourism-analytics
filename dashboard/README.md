# Dashboard data

Tableau dashboard of the Himachal Pradesh tourist-vehicle analysis, and the data behind it.

- **Live dashboard:** [Tableau Public](https://public.tableau.com/app/profile/rishiraj.karn/viz/HimachalPradeshTourist-VehicleAnalysisSimulatedData/1_DistrictOverview)
- **Workbook:** `Himachal_Tourism_Dashboard.twbx` (data packaged as extracts; opens in Tableau Desktop or Tableau Public)
- **Screenshots:** `dashboard_district_overview.png`, `dashboard_seasonality_segments.png`, `dashboard_forecast_anomalies.png` (pages 1-3)

> **Simulated data.** Everything here is built from `data/raw/himachal_tourism_100k.csv`, a
> simulated dataset modelled on checkpoint telemetry (see [`data/data_dictionary.md`](../data/data_dictionary.md)).
> It is not official government data, and no figure here should be read as a real Himachal statistic.

## Files

| File | Rows | Contents |
|---|---|---|
| `data/district_month.csv` | 288 | One row per district per month (12 districts × 24 months): trips, tourists, congestion, safety risk, accidents, accident rate, the two composite indices, K-Means segment, anomaly flag and confidence ("Not flagged" for the other 273), district centroid |
| `data/district_summary.csv` | 12 | One row per district: totals, accident rate, months spent in each segment, anomaly months, main segment, centroid |
| `data/daily_demand.csv` | 727 | One row per day: total tourists (empty on the 79 days with no records), plus the forecast and 95% interval on the 60-day hold-out |
| `data/forecast_models.csv` | 5 | Forecast model comparison: hold-out and rolling-origin cross-validation MAE and MAPE |

District coordinates are the mean latitude and longitude of each district's records, used only to place
districts on a map.

## Rebuilding the data

Run the pipeline first, then, from the repository root:

```bash
python dashboard/prepare_tableau_data.py
```

The script checks that the hold-out actuals in `forecast_results.csv` match the daily totals rebuilt
from the raw file, and that the anomaly confidence labels agree with `anomaly_confidence.csv`.
