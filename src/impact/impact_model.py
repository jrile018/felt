"""Signed relative price impact per metaorder, and power-law exponent
fitting for I(Q) ~ Q^alpha (the square-root law under test)."""

import numpy as np
import pandas as pd

_REQUIRED_METAORDER_COLUMNS = {"start"}
_REQUIRED_TRADE_COLUMNS = {"timestamp", "price"}


def attach_arrival_prices(metaorders: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Look up each metaorder's arrival price: the last known trade price
    strictly before the metaorder's own first trade (metaorders['start']).

    This is a per-metaorder LOCAL reference price, deliberately not a
    single global anchor for the whole session. A single global anchor
    lets a session's overall price drift -- typically far larger, over a
    full trading day, than any individual metaorder's own impact --
    swamp the size-vs-impact relationship the square-root law is about.
    (Confirmed empirically against the first real BTCUSDT pilot run:
    alpha and r2 were both near zero under a global-anchor design.)

    Adds an 'arrival_price' column. allow_exact_matches=False guarantees
    a metaorder's own first trade (sharing its 'start' timestamp) is
    never used as its own arrival price. A metaorder with nothing
    strictly before it in the trade tape (e.g. the session's very first
    metaorder) gets NaN -- propagated as NaN impact and dropped by
    fit_power_law's existing filters, not raised as an error.
    """
    missing_meta = _REQUIRED_METAORDER_COLUMNS - set(metaorders.columns)
    if missing_meta:
        raise ValueError(
            f"metaorders is missing required column(s): {sorted(missing_meta)}"
        )
    missing_trades = _REQUIRED_TRADE_COLUMNS - set(trades.columns)
    if missing_trades:
        raise ValueError(
            f"trades is missing required column(s): {sorted(missing_trades)}"
        )

    result = metaorders.copy().reset_index(drop=True)
    trades_sorted = trades.sort_values("timestamp").reset_index(drop=True)

    lookup = pd.DataFrame({"timestamp": result["start"]})
    merged = pd.merge_asof(
        lookup,
        trades_sorted[["timestamp", "price"]],
        on="timestamp",
        direction="backward",
        allow_exact_matches=False,
    )
    result["arrival_price"] = merged["price"].to_numpy()
    return result


def add_impact_features(
    metaorders_with_arrival_price: pd.DataFrame, daily_volume: float
) -> pd.DataFrame:
    if daily_volume <= 0:
        raise ValueError(f"daily_volume must be positive, got {daily_volume}")
    required = {"side", "vwap", "total_qty", "arrival_price"}
    missing = required - set(metaorders_with_arrival_price.columns)
    if missing:
        raise ValueError(
            f"metaorders_with_arrival_price is missing required column(s): "
            f"{sorted(missing)}"
        )

    df = metaorders_with_arrival_price.copy()
    arrival_price = df["arrival_price"]
    invalid = arrival_price.notna() & (arrival_price <= 0)
    if invalid.any():
        raise ValueError(
            f"arrival_price must be positive where present, found "
            f"{int(invalid.sum())} non-positive value(s)"
        )

    sign = np.where(df["side"] == "buy", 1.0, -1.0)
    df["impact"] = sign * (df["vwap"] - arrival_price) / arrival_price
    df["q_frac"] = df["total_qty"] / daily_volume
    return df


def fit_power_law(df: pd.DataFrame, min_q_frac: float = 1e-6) -> dict:
    """Fit |impact| = const * q_frac^alpha via OLS on logs.

    Rows with q_frac <= min_q_frac, zero impact, or a missing (NaN)
    impact -- e.g. a metaorder with no arrival price available -- are
    dropped: all three are degenerate in log space, not a source of
    signal.
    """
    d = df[
        (df["q_frac"] > min_q_frac)
        & (df["impact"] != 0)
        & df["impact"].notna()
    ]
    if len(d) < 2:
        raise ValueError(
            f"fit_power_law needs at least 2 non-degenerate rows after filtering "
            f"(q_frac > {min_q_frac}, impact != 0, impact not NaN), got {len(d)}"
        )

    x = np.log(d["q_frac"].to_numpy())
    y = np.log(d["impact"].abs().to_numpy())

    alpha, log_const = np.polyfit(x, y, 1)

    fitted = alpha * x + log_const
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    return {"alpha": alpha, "const": np.exp(log_const), "r2": r2, "n": len(d)}
