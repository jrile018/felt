"""Signed relative price impact per metaorder, and power-law exponent
fitting for I(Q) ~ Q^alpha (the square-root law under test)."""

import numpy as np
import pandas as pd


def add_impact_features(
    metaorders: pd.DataFrame, pre_trade_price: float, daily_volume: float
) -> pd.DataFrame:
    if pre_trade_price <= 0:
        raise ValueError(f"pre_trade_price must be positive, got {pre_trade_price}")
    if daily_volume <= 0:
        raise ValueError(f"daily_volume must be positive, got {daily_volume}")

    df = metaorders.copy()
    sign = np.where(df["side"] == "buy", 1.0, -1.0)
    df["impact"] = sign * (df["vwap"] - pre_trade_price) / pre_trade_price
    df["q_frac"] = df["total_qty"] / daily_volume
    return df


def fit_power_law(df: pd.DataFrame, min_q_frac: float = 1e-6) -> dict:
    """Fit |impact| = const * q_frac^alpha via OLS on logs.

    Rows with q_frac <= min_q_frac or zero impact are dropped — both are
    degenerate in log space, not a source of signal.
    """
    d = df[(df["q_frac"] > min_q_frac) & (df["impact"] != 0)]
    if len(d) < 2:
        raise ValueError(
            f"fit_power_law needs at least 2 non-degenerate rows after filtering "
            f"(q_frac > {min_q_frac} and impact != 0), got {len(d)}"
        )

    x = np.log(d["q_frac"].to_numpy())
    y = np.log(d["impact"].abs().to_numpy())

    alpha, log_const = np.polyfit(x, y, 1)

    fitted = alpha * x + log_const
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    return {"alpha": alpha, "const": np.exp(log_const), "r2": r2, "n": len(d)}
