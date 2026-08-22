"""Empirical post-trade impact-decay curve construction and exponential
kernel fitting: I(t) = perm + (peak - perm) * exp(-t / tau).

Builds on top of metaorders (impact.clustering.cluster_metaorders output)
and a continuous price tape to trace how price behaves *after* a
metaorder completes -- the transient/permanent impact decomposition
underlying the propagator models this project is testing.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

_REQUIRED_METAORDER_COLUMNS = {"end", "side"}
_REQUIRED_PRICE_COLUMNS = {"timestamp", "price"}


def attach_post_trade_prices(
    metaorders: pd.DataFrame, prices: pd.DataFrame, horizons_seconds: list
) -> pd.DataFrame:
    """For each metaorder, look up the most recent known price at
    metaorder['end'] + h seconds, for each horizon h in horizons_seconds.

    Adds one column per horizon, named f"price_at_{h:g}s". A horizon
    landing before the first available price tick yields NaN for that
    row/column (nothing to look up), which downstream aggregation
    (compute_impact_decay_curve) skips via pandas' default skipna mean.
    """
    missing_meta = _REQUIRED_METAORDER_COLUMNS - set(metaorders.columns)
    if missing_meta:
        raise ValueError(
            f"metaorders is missing required column(s): {sorted(missing_meta)}"
        )
    missing_prices = _REQUIRED_PRICE_COLUMNS - set(prices.columns)
    if missing_prices:
        raise ValueError(
            f"prices is missing required column(s): {sorted(missing_prices)}"
        )
    if any(h < 0 for h in horizons_seconds):
        raise ValueError(f"horizons_seconds must all be >= 0, got {horizons_seconds}")

    result = metaorders.copy().reset_index(drop=True)
    prices_sorted = prices.sort_values("timestamp").reset_index(drop=True)

    for h in horizons_seconds:
        lookup = pd.DataFrame(
            {"timestamp": result["end"] + pd.to_timedelta(h, unit="s")}
        )
        merged = pd.merge_asof(
            lookup, prices_sorted, on="timestamp", direction="backward"
        )
        result[f"price_at_{h:g}s"] = merged["price"].to_numpy()

    return result


def compute_impact_decay_curve(
    metaorders_with_post_prices: pd.DataFrame,
    horizons_seconds: list,
) -> pd.DataFrame:
    """Average signed relative impact across metaorders, at each horizon.

    Impact is measured against each metaorder's own local 'arrival_price'
    column (see impact.impact_model.attach_arrival_prices), not a single
    global anchor -- a global anchor lets session-wide price drift swamp
    the decay signal this curve is meant to isolate.

    Returns columns: horizon_seconds, mean_impact, std_impact, n.
    """
    if "side" not in metaorders_with_post_prices.columns:
        raise ValueError(
            "metaorders_with_post_prices is missing required column 'side'"
        )
    if "arrival_price" not in metaorders_with_post_prices.columns:
        raise ValueError(
            "metaorders_with_post_prices is missing required column 'arrival_price'"
        )

    arrival_price = metaorders_with_post_prices["arrival_price"]
    invalid = arrival_price.notna() & (arrival_price <= 0)
    if invalid.any():
        raise ValueError(
            f"arrival_price must be positive where present, found "
            f"{int(invalid.sum())} non-positive value(s)"
        )

    sign = np.where(metaorders_with_post_prices["side"] == "buy", 1.0, -1.0)

    rows = []
    for h in horizons_seconds:
        col = f"price_at_{h:g}s"
        if col not in metaorders_with_post_prices.columns:
            raise ValueError(
                f"metaorders_with_post_prices is missing column '{col}' "
                f"for horizon {h} -- run attach_post_trade_prices first"
            )
        impact = (
            sign
            * (metaorders_with_post_prices[col] - arrival_price)
            / arrival_price
        )
        rows.append(
            {
                "horizon_seconds": h,
                "mean_impact": impact.mean(),
                "std_impact": impact.std(),
                "n": int(impact.notna().sum()),
            }
        )

    return pd.DataFrame(rows)


def _decay_model(t, perm, peak, tau):
    return perm + (peak - perm) * np.exp(-t / tau)


def fit_decay_kernel(decay_curve: pd.DataFrame) -> dict:
    """Fit I(t) = perm + (peak - perm) * exp(-t / tau) to an empirical
    decay curve (output of compute_impact_decay_curve) via nonlinear
    least squares.

    Returns {"perm": float, "peak": float, "tau": float, "r2": float}.
    perm is the estimated permanent impact (t -> infinity); peak is the
    estimated impact immediately after the metaorder completes (t = 0);
    tau is the exponential decay time constant, in the same time units
    as horizon_seconds.
    """
    if len(decay_curve) < 4:
        raise ValueError(
            f"fit_decay_kernel needs at least 4 horizon points to fit 3 "
            f"parameters with a spare degree of freedom, got {len(decay_curve)}"
        )
    missing = {"horizon_seconds", "mean_impact"} - set(decay_curve.columns)
    if missing:
        raise ValueError(
            f"decay_curve is missing required column(s): {sorted(missing)}"
        )

    t = decay_curve["horizon_seconds"].to_numpy(dtype=float)
    y = decay_curve["mean_impact"].to_numpy(dtype=float)

    peak0 = y[np.argmin(t)]
    perm0 = y[np.argmax(t)]
    positive_t = t[t > 0]
    tau0 = max(float(positive_t.min()), 1.0) if len(positive_t) else 1.0

    try:
        params, _ = curve_fit(
            _decay_model,
            t,
            y,
            p0=[perm0, peak0, tau0],
            maxfev=10000,
            bounds=([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, np.inf]),
        )
    except RuntimeError as exc:
        raise ValueError(f"decay kernel fit did not converge: {exc}") from exc

    perm, peak, tau = params
    if tau <= 0:
        raise ValueError(
            f"fit_decay_kernel produced a non-physical tau <= 0 ({tau}); "
            f"the exponential decay model does not fit this data"
        )
    fitted = _decay_model(t, *params)
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"perm": perm, "peak": peak, "tau": tau, "r2": r2}


def _decay_model_power_law(t, perm, peak, t0, gamma):
    return perm + (peak - perm) * (1.0 + t / t0) ** (-gamma)


def fit_power_law_kernel(decay_curve: pd.DataFrame) -> dict:
    """Fit I(t) = perm + (peak - perm) * (1 + t/t0)^(-gamma) to an
    empirical decay curve via nonlinear least squares. Mirrors
    fit_decay_kernel's exponential fit but for a power-law decay shape
    -- the functional form the propagator-model literature (Bouchaud,
    Gefen, Potters, Wyart) generally favors over pure exponential decay.

    Returns {"perm": float, "peak": float, "t0": float, "gamma": float,
    "r2": float}. gamma is the power-law decay exponent -- the quantity
    Gatheral's (2010) necessary no-arbitrage condition (alpha + gamma >= 1,
    checked in impact.arbitrage.check_no_arbitrage_condition) is stated
    in terms of.
    """
    if len(decay_curve) < 5:
        raise ValueError(
            f"fit_power_law_kernel needs at least 5 horizon points to fit "
            f"4 parameters with a spare degree of freedom, got {len(decay_curve)}"
        )
    missing = {"horizon_seconds", "mean_impact"} - set(decay_curve.columns)
    if missing:
        raise ValueError(f"decay_curve is missing required column(s): {sorted(missing)}")

    t = decay_curve["horizon_seconds"].to_numpy(dtype=float)
    y = decay_curve["mean_impact"].to_numpy(dtype=float)

    peak0 = y[np.argmin(t)]
    perm0 = y[np.argmax(t)]
    positive_t = t[t > 0]
    t0_0 = max(float(positive_t.min()), 1.0) if len(positive_t) else 1.0

    try:
        params, _ = curve_fit(
            _decay_model_power_law,
            t,
            y,
            p0=[perm0, peak0, t0_0, 0.5],
            maxfev=20000,
            bounds=([-np.inf, -np.inf, 1e-6, 1e-3], [np.inf, np.inf, np.inf, 10.0]),
        )
    except RuntimeError as exc:
        raise ValueError(f"power-law decay kernel fit did not converge: {exc}") from exc

    perm, peak, t0, gamma = params
    fitted = _decay_model_power_law(t, *params)
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"perm": perm, "peak": peak, "t0": t0, "gamma": gamma, "r2": r2}


def _aicc(residuals: np.ndarray, n_params: int) -> float:
    """Small-sample-corrected AIC: AICc = AIC + 2k(k+1)/(n-k-1).

    Decay curves typically have very few horizon points relative to the
    3-4 fitted parameters here -- plain AIC under-penalizes the extra
    parameter in the power-law model in that regime (verified before
    this plan was written: it picked the power-law model even on
    exponential-generated data at n=10). AICc corrects for this.
    """
    n = len(residuals)
    if n - n_params - 1 <= 0:
        raise ValueError(
            f"AICc needs more data points than parameters (n={n}, "
            f"n_params={n_params}); at least {n_params + 2} points are required"
        )
    rss = np.sum(residuals**2)
    aic = n * np.log(rss / n) + 2 * n_params
    return aic + (2 * n_params * (n_params + 1)) / (n - n_params - 1)


def compare_decay_kernels(decay_curve: pd.DataFrame) -> dict:
    """Fit both an exponential and a power-law decay kernel to the same
    empirical decay curve, and compare them via AICc. Lower AICc is the
    better-supported kernel shape.

    Returns {"exponential": {"aicc": float, "params": dict | None,
    "error": str | None}, "power_law": {...}}. A model that fails to
    converge or lacks enough points gets aicc=inf and params=None rather
    than raising, so the comparison always returns both keys.
    """
    t = decay_curve["horizon_seconds"].to_numpy(dtype=float)
    y = decay_curve["mean_impact"].to_numpy(dtype=float)

    results = {}

    try:
        exp_fit = fit_decay_kernel(decay_curve)
        fitted = _decay_model(t, exp_fit["perm"], exp_fit["peak"], exp_fit["tau"])
        results["exponential"] = {
            "aicc": _aicc(y - fitted, n_params=3),
            "params": exp_fit,
            "error": None,
        }
    except ValueError as exc:
        results["exponential"] = {"aicc": float("inf"), "params": None, "error": str(exc)}

    try:
        pow_fit = fit_power_law_kernel(decay_curve)
        fitted = _decay_model_power_law(
            t, pow_fit["perm"], pow_fit["peak"], pow_fit["t0"], pow_fit["gamma"]
        )
        results["power_law"] = {
            "aicc": _aicc(y - fitted, n_params=4),
            "params": pow_fit,
            "error": None,
        }
    except ValueError as exc:
        results["power_law"] = {"aicc": float("inf"), "params": None, "error": str(exc)}

    return results
