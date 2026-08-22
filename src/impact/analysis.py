"""Bootstrap confidence intervals and functional-form comparison for
the fitted price-impact exponent, built on top of impact_model.

compare_impact_models fits all three candidate functional forms
(power law, linear, logarithmic) by nonlinear least squares directly
to the raw |impact| vs q_frac data — not to logged data for some
models and raw data for others — so their residuals live in the same
space and their AIC values are directly comparable.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from impact.impact_model import fit_power_law


def bootstrap_alpha(
    df: pd.DataFrame, n_boot: int = 1000, seed: int = 0, min_q_frac: float = 1e-6
) -> dict:
    """Bootstrap a confidence interval on the fitted power-law exponent.

    Resamples metaorders (rows of `df`) with replacement `n_boot` times,
    refits `fit_power_law` on each resample, and reports the 2.5th/97.5th
    percentiles of the resulting alpha distribution alongside the point
    estimate from the full sample. Resamples that don't survive
    `fit_power_law`'s own row-count guard are skipped, not counted.
    """
    point = fit_power_law(df, min_q_frac=min_q_frac)

    rng = np.random.default_rng(seed)
    n = len(df)
    alphas = []
    for _ in range(n_boot):
        sample = df.iloc[rng.integers(0, n, size=n)]
        try:
            alphas.append(fit_power_law(sample, min_q_frac=min_q_frac)["alpha"])
        except ValueError:
            continue

    alphas = np.array(alphas)
    return {
        "alpha": point["alpha"],
        "ci_low": np.percentile(alphas, 2.5),
        "ci_high": np.percentile(alphas, 97.5),
        "n_boot_used": len(alphas),
    }


def _power_law(q, c, alpha):
    return c * q**alpha


def _linear(q, a, b):
    return a * q + b


def _log(q, a, b):
    return a * np.log(q) + b


_MODELS = {
    "power_law": (_power_law, [1.0, 0.5], ["const", "alpha"]),
    "linear": (_linear, [1.0, 0.0], ["slope", "intercept"]),
    "log": (_log, [1.0, 0.0], ["slope", "intercept"]),
}


def compare_impact_models(df: pd.DataFrame, min_q_frac: float = 1e-6) -> dict:
    """Compare power-law, linear, and logarithmic functional forms for
    |impact| vs q_frac, all fit by nonlinear least squares to the same
    (raw, not logged) response variable so their AIC values are
    directly comparable. Lower AIC is the better-supported model.
    """
    d = df[
        (df["q_frac"] > min_q_frac)
        & (df["impact"] != 0)
        & df["impact"].notna()
    ]
    if len(d) < 3:
        raise ValueError(
            f"compare_impact_models needs at least 3 non-degenerate rows, got {len(d)}"
        )

    q = d["q_frac"].to_numpy()
    y = d["impact"].abs().to_numpy()

    results = {}
    for name, (func, p0, param_names) in _MODELS.items():
        try:
            params, _ = curve_fit(func, q, y, p0=p0, maxfev=10000)
        except RuntimeError as exc:
            results[name] = {"aic": float("inf"), "params": None, "error": str(exc)}
            continue
        residuals = y - func(q, *params)
        results[name] = {
            "aic": _aic(residuals, n_params=len(params)),
            "params": dict(zip(param_names, params)),
        }

    return results


def _aic(residuals: np.ndarray, n_params: int) -> float:
    """AIC for an OLS-equivalent fit, assuming Gaussian residuals:
    AIC = n*log(RSS/n) + 2k.
    """
    n = len(residuals)
    rss = np.sum(residuals**2)
    return n * np.log(rss / n) + 2 * n_params


def reconcile_kyle_lambda(
    power_law_params: dict, linear_params: dict, q_frac_reference: float
) -> dict:
    """Compare the directly-estimated Kyle's lambda (the linear model's
    slope from compare_impact_models) against the local impact
    sensitivity implied by the fitted square-root law at a reference
    order size.

    I(Q) = c * Q^alpha implies dI/dQ = alpha * c * Q^(alpha - 1) -- the
    "local" impact sensitivity a linear (Kyle-style) model would need to
    match at that specific order size. This function computes that
    implied sensitivity and compares it to the separately-estimated
    linear-model slope; a ratio far from 1 means Kyle's lambda and the
    sqrt law disagree on the magnitude of impact, as several empirical
    equity studies have found.

    power_law_params: {"const": c, "alpha": alpha} -- e.g.
        compare_impact_models(df)["power_law"]["params"].
    linear_params: {"slope": ..., "intercept": ...} -- e.g.
        compare_impact_models(df)["linear"]["params"]; "slope" is taken
        as the directly-estimated Kyle's lambda.
    q_frac_reference: the order size (as a fraction of daily volume) at
        which to evaluate the sqrt law's local sensitivity -- e.g. the
        median q_frac in the dataset the models were fit on.
    """
    if q_frac_reference <= 0:
        raise ValueError(
            f"q_frac_reference must be positive, got {q_frac_reference}"
        )

    c = power_law_params["const"]
    alpha = power_law_params["alpha"]
    kyle_lambda = linear_params["slope"]

    sqrt_law_implied_lambda = alpha * c * q_frac_reference ** (alpha - 1.0)
    ratio = (
        kyle_lambda / sqrt_law_implied_lambda
        if sqrt_law_implied_lambda != 0
        else float("nan")
    )

    return {
        "kyle_lambda": kyle_lambda,
        "sqrt_law_implied_lambda": sqrt_law_implied_lambda,
        "ratio": ratio,
        "q_frac_reference": q_frac_reference,
    }
