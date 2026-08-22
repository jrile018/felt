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
    pre_trade_price: float,
    horizons_seconds: list,
) -> pd.DataFrame:
    """Average signed relative impact across metaorders, at each horizon.

    Returns columns: horizon_seconds, mean_impact, std_impact, n.
    """
    if pre_trade_price <= 0:
        raise ValueError(f"pre_trade_price must be positive, got {pre_trade_price}")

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
            * (metaorders_with_post_prices[col] - pre_trade_price)
            / pre_trade_price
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
