"""
forecasting.py
===============
Builds a complete daily tourist-demand series (filling missing calendar
days by time interpolation, mirroring the IoT gap-filling practice used
elsewhere in the author's portfolio), selects an ARIMA(p, d, q) model by
minimum AIC, and evaluates its forecast on a held-out window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt

set_style()


def build_daily_series(df_clean: pd.DataFrame) -> tuple[pd.Series, int]:
    """Aggregate tourists to a daily total and reindex onto a complete
    calendar, filling missing sensor days via time interpolation.
    Returns (daily_series, n_missing_days_filled).
    """
    daily = (df_clean.groupby(df_clean["timestamp"].dt.normalize())["tourist_count"]
             .sum().rename("tourists"))
    daily.index.name = "date"

    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    n_missing = len(full_idx) - len(daily)
    daily = daily.reindex(full_idx).interpolate("time").round()
    daily.index.name = "date"
    return daily, n_missing


def stationarity_test(daily: pd.Series) -> tuple[float, float]:
    """Augmented Dickey-Fuller test; returns (statistic, p_value)."""
    adf_stat, adf_p, *_ = adfuller(daily.values)
    return adf_stat, adf_p


def select_arima(series: pd.Series, p_max: int = 3, d_max: int = 1, q_max: int = 3):
    """Grid-search ARIMA(p, d, q) by minimum AIC. Returns (best_aic, best_order, fitted_model)."""
    best = None
    for p in range(p_max + 1):
        for d in range(d_max + 1):
            for q in range(q_max + 1):
                if p == 0 and q == 0:
                    continue
                try:
                    m = ARIMA(series, order=(p, d, q)).fit()
                    if best is None or m.aic < best[0]:
                        best = (m.aic, (p, d, q), m)
                except Exception:
                    continue
    return best


def forecast_and_evaluate(daily: pd.Series, horizon: int = config.FORECAST_HORIZON):
    """Hold out the last `horizon` days, fit the AIC-selected ARIMA model on
    the remainder, forecast the horizon, and compute MAE / RMSE / MAPE
    against the actual held-out values.
    """
    train, test = daily.iloc[:-horizon], daily.iloc[-horizon:]
    best_aic, best_order, arima_fit = select_arima(train)

    forecast_res = arima_fit.get_forecast(steps=horizon)
    forecast_mean = forecast_res.predicted_mean
    conf = forecast_res.conf_int(alpha=0.05)

    y_true, y_pred = test.values, forecast_mean.values
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    metrics = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "MAPE (%)", "Test mean (context)"],
        "Value": [round(mae, 1), round(rmse, 1), round(mape, 2), round(test.mean(), 1)],
    })

    return {
        "train": train, "test": test, "best_order": best_order, "best_aic": best_aic,
        "model": arima_fit, "forecast_mean": forecast_mean, "conf_int": conf,
        "metrics": metrics,
    }


def plot_daily_series(daily: pd.Series):
    fig = plt.figure(figsize=(13, 5))
    plt.plot(daily.index, daily.values, color="#2c3e50", lw=0.9)
    plt.title("Daily Tourist Demand - Complete Interpolated Series")
    plt.xlabel("Date"); plt.ylabel("Total tourists / day")
    plt.tight_layout()
    save_fig(fig, "daily_demand_series")
    return fig


def plot_forecast(result: dict):
    train, test = result["train"], result["test"]
    y_true, y_pred = test.values, result["forecast_mean"].values
    conf = result["conf_int"]
    best_order = result["best_order"]

    fig = plt.figure(figsize=(14, 6))
    hist = train.iloc[-120:]
    plt.plot(hist.index, hist.values, color="#7f8c8d", label="Training (recent)")
    plt.plot(test.index, y_true, color="#2c3e50", lw=2, label="Actual (test)")
    plt.plot(test.index, y_pred, color="#e74c3c", lw=2, ls="--", label="ARIMA forecast")
    plt.fill_between(test.index, conf.iloc[:, 0], conf.iloc[:, 1],
                      color="#e74c3c", alpha=0.15, label="95% CI")
    plt.title(f"Actual vs ARIMA{best_order} Forecast - Daily Tourist Demand")
    plt.xlabel("Date"); plt.ylabel("Total tourists / day")
    plt.legend(); plt.tight_layout()
    save_fig(fig, "forecast_vs_actual")
    return fig
