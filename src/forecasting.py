"""
forecasting.py
===============
Builds a daily tourist-demand series and forecasts it.

Missing days.  The records stop at the 27th of every month, so days 28-31
(about 11% of the calendar) have no data.  They are **left missing**, not
interpolated: the state-space SARIMAX (and the comparison ARIMA) handle
missing observations directly through the Kalman filter, and every error
metric and interval-coverage figure is computed on **observed days only**.
Interpolated values are smooth and easy to predict, so scoring on them would
flatter the model.  The two simple baselines need a value for every day, so
they use the last observed value (naive) or the value 364 days earlier,
interpolated within the training data only where that day is missing
(seasonal naive).

Why not a plain ARIMA?  The daily series has a very strong *annual* cycle
(roughly 480 tourists/day in February versus ~1,800 in June) but almost no
weekly pattern.  A non-seasonal ARIMA cannot represent the annual cycle, so
on the last 60 days it does no better than simply repeating the last
observed value.  The main model here is therefore a **regression with
ARMA errors and annual Fourier terms** (a "dynamic harmonic regression"):

    log(1 + demand_t) = c + sum_k [a_k sin(2*pi*k*t/365.25)
                                   + b_k cos(2*pi*k*t/365.25)] + ARMA(1,1) error

The number of harmonics K is chosen by rolling-origin cross-validation on
the training data only, so the final 60-day holdout stays untouched.

Everything is judged against honest baselines (naive, seasonal-naive and
the previous AIC-selected ARIMA) using **rolling-origin cross-validation**
rather than a single holdout window, and the 95% prediction intervals are
checked for empirical coverage.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from . import config
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt

set_style()

# Reference date for the Fourier phase. Using a fixed calendar anchor (rather
# than the first training day) keeps the seasonal phase identical in every
# cross-validation fold and in the final model.
_FOURIER_ANCHOR = pd.Timestamp("2000-01-01")


# --------------------------------------------------------------------------
# Series preparation
# --------------------------------------------------------------------------
def build_daily_series(df_clean: pd.DataFrame,
                       interpolate: bool = False) -> tuple[pd.Series, int]:
    """Aggregate tourists to a daily total on a complete calendar.

    Days with no records are left as NaN (the default) so that models treat
    them as missing and metrics ignore them; `interpolate=True` restores the
    earlier time-interpolated series. Returns (daily_series, n_missing_days).
    """
    daily = (df_clean.groupby(df_clean["timestamp"].dt.normalize())["tourist_count"]
             .sum().rename("tourists"))
    daily.index.name = "date"

    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    n_missing = len(full_idx) - len(daily)
    daily = daily.reindex(full_idx)
    if interpolate:
        daily = daily.interpolate("time").round()
    daily.index.name = "date"
    return daily, n_missing


def stationarity_test(daily: pd.Series) -> tuple[float, float]:
    """Augmented Dickey-Fuller test; returns (statistic, p_value).
    ADF needs an unbroken series, so missing days are interpolated for this
    descriptive test only."""
    adf_stat, adf_p, *_ = adfuller(daily.interpolate("time").dropna().values)
    return adf_stat, adf_p


# --------------------------------------------------------------------------
# Forecasting models
# --------------------------------------------------------------------------
def select_arima(series: pd.Series, p_max: int = 3, d_max: int = 1, q_max: int = 3):
    """Grid-search ARIMA(p, d, q) by minimum AIC. Returns (best_aic, best_order, fitted_model).

    Kept as the *previous* modelling approach so it can be compared fairly
    against the seasonal model in the cross-validation table.
    """
    best = None
    with warnings.catch_warnings():
        # Grid search tries many orders; start-parameter / convergence notices
        # for poor candidates are expected and not actionable.
        warnings.simplefilter("ignore")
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


def fourier_terms(index: pd.DatetimeIndex, k: int,
                  period: float = config.ANNUAL_PERIOD) -> pd.DataFrame:
    """Annual sine/cosine pairs for harmonics 1..k, as regression inputs."""
    t = (index - _FOURIER_ANCHOR).days.values.astype(float)
    cols = {}
    for h in range(1, k + 1):
        cols[f"sin{h}"] = np.sin(2 * np.pi * h * t / period)
        cols[f"cos{h}"] = np.cos(2 * np.pi * h * t / period)
    return pd.DataFrame(cols, index=index)


def fit_fourier_sarimax(train: pd.Series, k: int,
                        order: tuple = config.FORECAST_ERROR_ORDER):
    """Fit log1p(demand) ~ constant + annual Fourier(K) with ARMA errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        model = SARIMAX(np.log1p(train), exog=fourier_terms(train.index, k),
                        order=order, trend="c")
        return model.fit(disp=False, maxiter=300)


def forecast_fourier(fit, index: pd.DatetimeIndex, k: int, alpha: float = 0.05):
    """Forecast `index` with a fitted Fourier-SARIMAX model.

    Returns (mean, conf_int) on the original (tourists/day) scale; intervals
    are computed on the log scale and then back-transformed.
    """
    res = fit.get_forecast(steps=len(index), exog=fourier_terms(index, k))
    mean = pd.Series(np.expm1(res.predicted_mean.values), index=index, name="forecast")
    ci = res.conf_int(alpha=alpha)
    conf = pd.DataFrame({"lower": np.expm1(ci.iloc[:, 0].values),
                         "upper": np.expm1(ci.iloc[:, 1].values)}, index=index)
    return mean, conf


def naive_forecast(train: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Repeat the last observed (non-missing) value over the whole horizon."""
    return np.repeat(float(train.dropna().iloc[-1]), len(index))


def seasonal_naive_forecast(train: pd.Series, index: pd.DatetimeIndex,
                            lag: int = config.SEASONAL_NAIVE_LAG) -> np.ndarray:
    """Forecast each day with the value observed `lag` days earlier
    (364 days = same weekday, one year ago). Uses training data only; where
    that day is missing, it is interpolated from neighbouring training days."""
    past = train.interpolate("time").reindex(index - pd.Timedelta(days=lag))
    if past.isna().any():
        raise ValueError("Seasonal-naive needs at least `lag` days of history "
                         "before every forecast date.")
    return past.values.astype(float)


# --------------------------------------------------------------------------
# Metrics and cross-validation
# --------------------------------------------------------------------------
def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE / RMSE / MAPE on observed days only (missing actuals are skipped)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    obs = np.isfinite(y_true)
    y_true, y_pred = y_true[obs], y_pred[obs]
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE (%)": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def _coverage(y_true: np.ndarray, conf: pd.DataFrame) -> float:
    """Share (%) of observed days inside the prediction interval."""
    y = np.asarray(y_true, float)
    obs = np.isfinite(y)
    inside = (y >= conf["lower"].values) & (y <= conf["upper"].values)
    return float(np.mean(inside[obs]) * 100)


def rolling_origins(n_obs: int, horizon: int, step: int = config.CV_STEP,
                    min_train: int = config.CV_MIN_TRAIN) -> list[int]:
    """Training-window sizes for expanding-window cross-validation.

    The last origin leaves exactly `horizon` days to forecast; earlier ones
    step back by `step` days while at least `min_train` days remain to train on.
    """
    return list(range(n_obs - horizon, min_train - 1, -step))[::-1]


def select_fourier_k(series: pd.Series, horizon: int = config.FORECAST_HORIZON,
                     candidates: tuple = config.FOURIER_K_CANDIDATES):
    """Choose the number of annual harmonics K by rolling-origin CV (lowest
    mean MAE). Returns (best_k, table_of_scores)."""
    origins = rolling_origins(len(series), horizon)
    rows = []
    for k in candidates:
        maes, mapes = [], []
        for n in origins:
            tr, te = series.iloc[:n], series.iloc[n:n + horizon]
            mean, _ = forecast_fourier(fit_fourier_sarimax(tr, k), te.index, k)
            s = _scores(te.values, mean.values)
            maes.append(s["MAE"]); mapes.append(s["MAPE (%)"])
        rows.append({"K": k, "CV MAE": np.mean(maes), "CV MAPE (%)": np.mean(mapes)})
    table = pd.DataFrame(rows).set_index("K")
    return int(table["CV MAE"].idxmin()), table


def rolling_origin_cv(series: pd.Series, k: int,
                      horizon: int = config.FORECAST_HORIZON,
                      include_arima: bool = True) -> pd.DataFrame:
    """Expanding-window cross-validation of every model, one row per
    (fold, model) with MAE / RMSE / MAPE and, for the seasonal model,
    the empirical coverage of its 95% prediction interval."""
    rows = []
    for n in rolling_origins(len(series), horizon):
        tr, te = series.iloc[:n], series.iloc[n:n + horizon]
        y = te.values

        mean, conf = forecast_fourier(fit_fourier_sarimax(tr, k), te.index, k)
        snaive = seasonal_naive_forecast(tr, te.index)
        preds = {
            "Naive (last value)": naive_forecast(tr, te.index),
            "Seasonal naive (364 d)": snaive,
            f"Fourier-SARIMAX (K={k})": mean.values,
            "Blend (SARIMAX + seasonal naive)": 0.5 * mean.values + 0.5 * snaive,
        }
        if include_arima:
            _, _, arima_fit = select_arima(tr)
            preds["ARIMA (AIC grid, previous model)"] = (
                arima_fit.get_forecast(steps=len(te)).predicted_mean.values)

        for name, p in preds.items():
            row = {"train_days": n, "fold_start": te.index[0], "model": name, **_scores(y, p)}
            if name.startswith("Fourier"):
                row["PI coverage (%)"] = _coverage(y, conf)
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    """Average the fold scores per model and sort by MAE."""
    cols = ["MAE", "RMSE", "MAPE (%)"]
    out = cv.groupby("model")[cols].mean()
    out["Median MAPE (%)"] = cv.groupby("model")["MAPE (%)"].median()
    out["Folds"] = cv.groupby("model").size()
    return out.sort_values("MAE").round(1)


def forecast_and_evaluate(daily: pd.Series, horizon: int = config.FORECAST_HORIZON,
                          include_arima: bool = True):
    """Full forecasting evaluation.

    1. Hold out the last `horizon` days (never used for any choice below).
    2. Choose the number of annual harmonics K by rolling-origin CV on the
       training part only.
    3. Fit the Fourier-SARIMAX model on the training part, forecast the
       holdout with 95% prediction intervals, and score it.
    4. Score the baselines on the same holdout, and run rolling-origin CV
       over the whole series to compare all models across many windows.
    """
    train, test = daily.iloc[:-horizon], daily.iloc[-horizon:]

    best_k, k_table = select_fourier_k(train, horizon)
    fit = fit_fourier_sarimax(train, best_k)
    forecast_mean, conf = forecast_fourier(fit, test.index, best_k)

    y_true, y_pred = test.values, forecast_mean.values
    sc = _scores(y_true, y_pred)
    coverage = _coverage(y_true, conf)
    metrics = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "MAPE (%)", "Test mean (context)", "95% PI coverage (%)",
                   "Observed test days"],
        "Value": [round(sc["MAE"], 1), round(sc["RMSE"], 1), round(sc["MAPE (%)"], 2),
                  round(test.mean(), 1), round(coverage, 1), int(test.notna().sum())],
    })

    # Same holdout, simpler models -------------------------------------------
    snaive = seasonal_naive_forecast(train, test.index)
    holdout = {
        "Naive (last value)": naive_forecast(train, test.index),
        "Seasonal naive (364 d)": snaive,
        f"Fourier-SARIMAX (K={best_k})": y_pred,
        "Blend (SARIMAX + seasonal naive)": 0.5 * y_pred + 0.5 * snaive,
    }
    if include_arima:
        _, _, arima_fit = select_arima(train)
        holdout["ARIMA (AIC grid, previous model)"] = (
            arima_fit.get_forecast(steps=horizon).predicted_mean.values)
    holdout_cmp = (pd.DataFrame({m: _scores(y_true, p) for m, p in holdout.items()})
                   .T.sort_values("MAE").round(1))

    cv = rolling_origin_cv(daily, best_k, horizon, include_arima)

    return {
        "train": train, "test": test,
        "best_order": tuple(config.FORECAST_ERROR_ORDER), "best_aic": float(fit.aic),
        "fourier_k": best_k, "k_selection": k_table.round(1),
        "model": fit, "forecast_mean": forecast_mean,
        "conf_int": conf, "metrics": metrics,
        "baseline_forecasts": {m: p for m, p in holdout.items()
                               if m.startswith("Seasonal") or m.startswith("Naive")},
        "holdout_comparison": holdout_cmp,
        "cv_results": cv, "cv_summary": summarise_cv(cv),
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_daily_series(daily: pd.Series):
    fig = plt.figure(figsize=(13, 5))
    plt.plot(daily.index, daily.values, color="#2c3e50", lw=0.9)
    plt.title("Daily Tourist Demand (gaps = days with no records, left missing)")
    plt.xlabel("Date"); plt.ylabel("Total tourists / day")
    plt.tight_layout()
    save_fig(fig, "daily_demand_series")
    return fig


def plot_forecast(result: dict):
    train, test = result["train"], result["test"]
    y_true, y_pred = test.values, result["forecast_mean"].values
    conf, k = result["conf_int"], result["fourier_k"]

    fig = plt.figure(figsize=(14, 6))
    hist = train.iloc[-120:]
    plt.plot(hist.index, hist.values, color="#7f8c8d", label="Training (recent)")
    plt.plot(test.index, y_true, color="#2c3e50", lw=2, label="Actual (test)")
    plt.plot(test.index, y_pred, color="#e74c3c", lw=2, ls="--",
             label=f"Fourier-SARIMAX forecast (K={k})")
    plt.plot(test.index, result["baseline_forecasts"]["Seasonal naive (364 d)"],
             color="#2980b9", lw=1.3, ls=":", label="Seasonal naive (same day last year)")
    plt.fill_between(test.index, conf["lower"], conf["upper"],
                     color="#e74c3c", alpha=0.15, label="95% prediction interval")
    plt.title(f"Actual vs Forecast - Daily Tourist Demand "
              f"(annual harmonics K={k}, ARMA{result['best_order']} errors)")
    plt.xlabel("Date"); plt.ylabel("Total tourists / day")
    plt.legend(); plt.tight_layout()
    save_fig(fig, "forecast_vs_actual")
    return fig


def plot_model_comparison(cv_summary: pd.DataFrame):
    """Bar chart of rolling-origin CV error for every model (lower is better)."""
    s = cv_summary.sort_values("MAE", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    colours = ["#e74c3c" if m.startswith("Fourier") else "#95a5a6" for m in s.index]
    axes[0].barh(s.index, s["MAE"], color=colours)
    axes[0].set_title("Mean MAE (tourists/day)"); axes[0].set_xlabel("MAE")
    axes[1].barh(s.index, s["MAPE (%)"], color=colours)
    axes[1].set_title("Mean MAPE (%)"); axes[1].set_xlabel("MAPE (%)")
    for ax, col in zip(axes, ["MAE", "MAPE (%)"]):
        for y, v in enumerate(s[col]):
            ax.text(v, y, f" {v:.1f}", va="center", fontsize=9)
    fig.suptitle(f"Rolling-origin cross-validation ({int(s['Folds'].iloc[0])} folds x "
                 f"{config.FORECAST_HORIZON}-day horizon)", fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "forecast_model_comparison")
    return fig
