"""
simulation_check.py
====================
Does the method find what it should?  A simulation study with known answers.

The dataset is a structured stand-in, so its "findings" cannot be checked
against reality.  What *can* be checked is the method itself: plant an effect
of known size in data shaped exactly like the real panel, run the same model,
and see whether the model recovers it.  This answers three questions a
reviewer will ask before any real data arrives:

1. **Accident model (RQ2).**  When congestion truly raises the accident rate
   within a district-month by a known amount, does the Poisson fixed-effects
   model (district + calendar-month effects, trips as exposure) estimate that
   amount without bias?  How often does it detect it (power), how often does
   it report an effect that is not there (false-positive rate), and do its
   95% intervals contain the truth 95% of the time?
2. **Between versus within.**  When congestion is linked to accidents only
   *between* districts and seasons, does the pooled model report a spurious
   effect that the fixed-effects model correctly removes?  This mirrors the
   real finding (pooled 1.38 -> 0.84 with fixed effects).
3. **Anomaly detection (RQ3).**  When unusual district-months of known size
   are inserted, which detector (raw or seasonally adjusted) finds them?

It also answers "how much real data is needed?" by repeating (1) on panels
with 4 and 6 years instead of 2.

Inference with 12 districts.  Standard errors clustered by district are
known to be too small when there are few clusters.  Each study therefore
reports three versions of the p-value: district-clustered (normal
reference, as in the main analysis), the same with a t distribution on
(clusters - 1) degrees of freedom, and heteroskedasticity-robust (HC1).

Data-generating process for (1)-(2): the covariates, trips, district and
month structure are the real panel's.  Baseline district and month effects
and the other covariates' coefficients come from the model fitted on the
real data; only the congestion coefficient is replaced by the planted value.
Counts are drawn from a negative binomial whose over-dispersion is estimated
from the real data (on this dataset it is essentially zero, so the counts are
effectively Poisson, matching the real deviance/df of about 1.2).

Run with ``python -m src.simulation_check`` (about 6 minutes).  Results are
written to ``data/processed/simulation_*.csv`` and
``images/simulation_power.png``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import config
from .anomaly_detection import seasonally_adjust
from .visualization import save_fig, set_style

import matplotlib.pyplot as plt

set_style()

N_REPS = 500                        # simulated datasets per scenario
PLANTED_IRRS = (1.0, 1.1, 1.2, 1.3, 1.5)
YEARS_SCENARIOS = (2, 4, 6)
YEARS_IRRS = (1.0, 1.1, 1.2)
ANOMALY_SHIFTS = (2.0, 3.0, 4.0)    # size of inserted anomalies, in residual SDs
ANOMALY_N_CELLS = 10
ANOMALY_REPS = 50
SA_SHIFT_COLS = ("Total_Tourists", "Accidents", "Avg_Congestion")

_FORMULA_FE = ("Accidents ~ Avg_Congestion + Bad_Weather_Share + Weekend_Share"
               " + Avg_Occupancy + C(district) + C(month)")


# --------------------------------------------------------------------------
# Accident model
# --------------------------------------------------------------------------
def _standardise(features: pd.DataFrame) -> pd.DataFrame:
    z = features.copy()
    for c in config.FE_COVARIATES:
        z[c] = (z[c] - z[c].mean()) / z[c].std()
    return z


def _fit(z: pd.DataFrame, formula: str = _FORMULA_FE, cov: str = "cluster"):
    kw = dict(family=sm.families.Poisson(), offset=np.log(z["Trip_Records"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cov == "cluster":
            return smf.glm(formula, z, **kw).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(z["district"])[0]})
        return smf.glm(formula, z, **kw).fit(cov_type="HC1")


def calibrate(features: pd.DataFrame) -> dict:
    """Fit the fixed-effects model on the real panel and keep what the
    simulation needs: the linear predictor without congestion, and the
    negative-binomial over-dispersion."""
    z = _standardise(features)
    fit = _fit(z)
    beta_c = float(fit.params["Avg_Congestion"])
    eta_without = np.log(fit.fittedvalues.values) - beta_c * z["Avg_Congestion"].values
    mu = fit.fittedvalues.values
    y = z["Accidents"].values
    alpha = max(float(np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)), 1e-6)
    return {"z": z, "eta_without": eta_without, "alpha": alpha, "real_irr": float(np.exp(beta_c))}


def _draw_nb(mu: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Negative binomial (Var = mu + alpha * mu^2) as a gamma-Poisson mixture."""
    lam = rng.gamma(shape=1 / alpha, scale=alpha * mu)
    return rng.poisson(lam)


def _summarise(name: str, truth: float, est: list, lo: list, hi: list, p_cl: list, p_hc: list,
               p_t: list, lo_t: list, hi_t: list) -> dict:
    est, lo, hi, lo_t, hi_t = map(np.array, (est, lo, hi, lo_t, hi_t))
    return {
        "Scenario": name, "Planted IRR": truth,
        "Mean estimated IRR": round(float(np.exp(np.mean(np.log(est)))), 3),
        "Bias (%)": round(100 * (float(np.exp(np.mean(np.log(est)))) / truth - 1), 1),
        "95% CI contains truth (%)": round(100 * float(np.mean((lo <= truth) & (truth <= hi))), 1),
        "Detected, p < 0.05 (district-clustered) (%)": round(100 * float(np.mean(np.array(p_cl) < 0.05)), 1),
        "Detected, p < 0.05 (HC1) (%)": round(100 * float(np.mean(np.array(p_hc) < 0.05)), 1),
        "95% CI contains truth, t(G-1) (%)": round(100 * float(np.mean((lo_t <= truth) & (truth <= hi_t))), 1),
        "Detected, p < 0.05 (clustered, t(G-1)) (%)": round(100 * float(np.mean(np.array(p_t) < 0.05)), 1),
        "Reps": len(est),
    }


def recovery_study(cal: dict, irrs=PLANTED_IRRS, n_reps: int = N_REPS,
                   seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Plant each congestion IRR and refit the real model on simulated counts."""
    rng = np.random.default_rng(seed)
    z = cal["z"].copy()
    g = z["district"].nunique()
    q = stats.t.ppf(0.975, g - 1)
    rows = []
    for irr in irrs:
        est, lo, hi, p_cl, p_hc, p_t, lo_t, hi_t = [], [], [], [], [], [], [], []
        mu = np.exp(cal["eta_without"] + np.log(irr) * z["Avg_Congestion"].values)
        for _ in range(n_reps):
            z["Accidents"] = _draw_nb(mu, cal["alpha"], rng)
            f, f_hc = _fit(z), _fit(z, cov="HC1")
            ci = np.exp(f.conf_int().loc["Avg_Congestion"])
            est.append(np.exp(f.params["Avg_Congestion"])); lo.append(ci[0]); hi.append(ci[1])
            p_cl.append(f.pvalues["Avg_Congestion"]); p_hc.append(f_hc.pvalues["Avg_Congestion"])
            # Small-sample correction: t distribution with (clusters - 1) df
            b, se = f.params["Avg_Congestion"], f.bse["Avg_Congestion"]
            p_t.append(2 * stats.t.sf(abs(b / se), g - 1))
            lo_t.append(np.exp(b - q * se)); hi_t.append(np.exp(b + q * se))
        rows.append(_summarise("Within-district effect (2 years)", irr, est, lo, hi, p_cl, p_hc,
                               p_t, lo_t, hi_t))
    return pd.DataFrame(rows)


def between_only_study(cal: dict, between_irr: float = 1.5, n_reps: int = N_REPS,
                       seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """No within-district-month effect at all, but districts and months with
    more congestion have more accidents. The pooled model should be fooled;
    the fixed-effects model should not."""
    rng = np.random.default_rng(seed + 1)
    z = cal["z"].copy()
    cong = z["Avg_Congestion"]
    d_mean = cong.groupby(z["district"]).transform("mean")
    m_mean = cong.groupby(z["month"]).transform("mean")
    between = (d_mean + m_mean) / (d_mean + m_mean).std()
    mu = np.exp(cal["eta_without"] + np.log(between_irr) * between.values)
    pooled_est, pooled_p, fe_est, fe_lo, fe_hi, fe_p, fe_phc = [], [], [], [], [], [], []
    for _ in range(n_reps):
        z["Accidents"] = _draw_nb(mu, cal["alpha"], rng)
        pooled = _fit(z, "Accidents ~ Avg_Congestion")
        fe, fe_hc = _fit(z), _fit(z, cov="HC1")
        pooled_est.append(np.exp(pooled.params["Avg_Congestion"]))
        pooled_p.append(pooled.pvalues["Avg_Congestion"])
        ci = np.exp(fe.conf_int().loc["Avg_Congestion"])
        fe_est.append(np.exp(fe.params["Avg_Congestion"])); fe_lo.append(ci[0]); fe_hi.append(ci[1])
        fe_p.append(fe.pvalues["Avg_Congestion"]); fe_phc.append(fe_hc.pvalues["Avg_Congestion"])
    return pd.DataFrame([
        {"Model": "Pooled (congestion only)", "True within effect": 1.0,
         "Mean estimated IRR": round(float(np.exp(np.mean(np.log(pooled_est)))), 3),
         "Reports an effect, p < 0.05 (%)": round(100 * float(np.mean(np.array(pooled_p) < 0.05)), 1)},
        {"Model": "District + month fixed effects", "True within effect": 1.0,
         "Mean estimated IRR": round(float(np.exp(np.mean(np.log(fe_est)))), 3),
         "Reports an effect, p < 0.05 (%)": round(100 * float(np.mean(np.array(fe_p) < 0.05)), 1)},
    ])


def _expand_years(cal: dict, n_years: int, rng: np.random.Generator) -> dict:
    """A longer panel with the same structure: each extra year re-uses, for
    every district and calendar month, the covariates of one of the two real
    years chosen at random."""
    if n_years == 2:
        return cal
    z = cal["z"].assign(_eta=cal["eta_without"])
    blocks = [z]
    for extra in range(n_years - 2):
        pick = rng.integers(0, 2, size=len(z) // 2)
        base = z.sort_values(["district", "month", "year"]).reset_index(drop=True)
        rows = base.iloc[np.arange(0, len(base), 2) + pick].copy()
        rows["year"] = int(z["year"].max()) + 1 + extra
        blocks.append(rows)
    big = pd.concat(blocks, ignore_index=True)
    return {"z": big.drop(columns="_eta"), "eta_without": big["_eta"].values,
            "alpha": cal["alpha"], "real_irr": cal["real_irr"]}


def sample_size_study(cal: dict, years=YEARS_SCENARIOS, irrs=YEARS_IRRS,
                      n_reps: int = N_REPS, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Power and false-positive rate with 2, 4 and 6 years of data."""
    rng = np.random.default_rng(seed + 2)
    out = []
    for n_years in years:
        c = _expand_years(cal, n_years, rng)
        # 2 years re-uses the main study's seed, so its rows match that table
        t = recovery_study(c, irrs, n_reps, seed if n_years == 2 else seed + 10 * n_years)
        t["Scenario"] = f"Within-district effect ({n_years} years)"
        t.insert(1, "Years of data", n_years)
        out.append(t)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------
# Anomaly detection
# --------------------------------------------------------------------------
def anomaly_recovery_study(features: pd.DataFrame, shifts=ANOMALY_SHIFTS,
                           n_cells: int = ANOMALY_N_CELLS, n_reps: int = ANOMALY_REPS,
                           contamination: float = config.ISOLATION_CONTAMINATION,
                           seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Insert `n_cells` unusual district-months and see which detector finds them.

    Each inserted cell has tourists, accidents and congestion moved by `shift`
    standard deviations of their seasonally adjusted residual (tourists and
    accidents on the log scale), in a random direction per cell. The cells
    are chosen at random, so most are ordinary months - the realistic case of
    "something odd happened in a normal month". Recall is the share of
    inserted cells flagged at the usual 5% rate.
    """
    rng = np.random.default_rng(seed + 3)
    cols = config.CLUSTER_FEATURES
    resid_sd = seasonally_adjust(features).std()
    rows = []
    for shift in shifts:
        rec_raw, rec_sa = [], []
        for _ in range(n_reps):
            f = features.copy()
            f[list(SA_SHIFT_COLS)] = f[list(SA_SHIFT_COLS)].astype(float)
            idx = rng.choice(len(f), size=n_cells, replace=False)
            sign = rng.choice([-1.0, 1.0], size=n_cells)
            for c in SA_SHIFT_COLS:
                delta = sign * shift * resid_sd[c]
                if c in ("Total_Tourists", "Accidents"):
                    vals = np.log1p(f.loc[f.index[idx], c].values) + delta
                    f.loc[f.index[idx], c] = np.clip(np.expm1(vals), 0, None)
                else:
                    f.loc[f.index[idx], c] = f.loc[f.index[idx], c].values + delta
            for name, X, store in (
                    ("raw", StandardScaler().fit_transform(f[cols]), rec_raw),
                    ("sa", StandardScaler().fit_transform(seasonally_adjust(f)), rec_sa)):
                flag = IsolationForest(contamination=contamination, n_estimators=300,
                                       random_state=seed).fit_predict(X) == -1
                store.append(flag[idx].mean())
        rows.append({"Inserted shift (residual SDs)": shift,
                     "Recall, raw features (%)": round(100 * float(np.mean(rec_raw)), 1),
                     "Recall, seasonally adjusted (%)": round(100 * float(np.mean(rec_sa)), 1),
                     "Inserted cells per run": n_cells, "Runs": n_reps})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def plot_power(sample_size: pd.DataFrame, recovery: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(recovery["Planted IRR"], recovery["Detected, p < 0.05 (district-clustered) (%)"],
            "o-", color="#c0392b", label="2 years, district-clustered SE")
    ax.plot(recovery["Planted IRR"], recovery["Detected, p < 0.05 (clustered, t(G-1)) (%)"],
            "^-.", color="#2980b9", label="2 years, district-clustered SE + t(11)")
    ax.plot(recovery["Planted IRR"], recovery["Detected, p < 0.05 (HC1) (%)"],
            "s--", color="#7f8c8d", label="2 years, HC1 SE")
    ax.axhline(80, color="k", ls=":", lw=1); ax.axhline(5, color="k", ls=":", lw=1)
    ax.set_xlabel("Planted congestion IRR per 1 SD (1.0 = no effect)")
    ax.set_ylabel("% of simulations with p < 0.05")
    ax.set_title("Power and false-positive rate (2 years)")
    ax.legend(fontsize=9)

    ax = axes[1]
    for irr, colour in zip(YEARS_IRRS, ("#7f8c8d", "#e67e22", "#c0392b")):
        d = sample_size[sample_size["Planted IRR"] == irr]
        ax.plot(d["Years of data"], d["Detected, p < 0.05 (clustered, t(G-1)) (%)"], "o-",
                color=colour, label=f"Planted IRR {irr}")
    ax.axhline(80, color="k", ls=":", lw=1); ax.axhline(5, color="k", ls=":", lw=1)
    ax.set_xticks(list(YEARS_SCENARIOS))
    ax.set_xlabel("Years of data (12 districts)")
    ax.set_ylabel("% with p < 0.05 (district-clustered, t(11))")
    ax.set_title("How much data is needed?")
    ax.legend(fontsize=9)
    fig.suptitle("Simulation check: can the accident model find a known effect?",
                 fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "simulation_power")
    return fig


# --------------------------------------------------------------------------
def run(features: pd.DataFrame | None = None) -> dict:
    """Run every study and write the results."""
    if features is None:
        features = pd.read_csv(config.PROCESSED_DIR / "clustered_dataset.csv")
    cal = calibrate(features)
    recovery = recovery_study(cal)
    between = between_only_study(cal)
    sample_size = sample_size_study(cal)
    anomaly = anomaly_recovery_study(features)
    out = config.PROCESSED_DIR
    recovery.to_csv(out / "simulation_accident_recovery.csv", index=False)
    between.to_csv(out / "simulation_between_vs_within.csv", index=False)
    sample_size.to_csv(out / "simulation_sample_size.csv", index=False)
    anomaly.to_csv(out / "simulation_anomaly_recovery.csv", index=False)
    plot_power(sample_size, recovery)
    return {"calibration": {"real_irr": cal["real_irr"], "nb_alpha": cal["alpha"]},
            "recovery": recovery, "between": between,
            "sample_size": sample_size, "anomaly": anomaly}


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    res = run()
    print("Calibration:", res["calibration"])
    for k in ("recovery", "between", "sample_size", "anomaly"):
        print(f"\n== {k}"); print(res[k].to_string(index=False))
