"""Groups consecutive same-taker-side trades into metaorders.

This is the coarse first-pass heuristic flagged in docs/PROJECT.md's
risk section: it does not attempt to separate multiple traders'
interleaved same-side flow. Phase 5 sensitivity-tests this assumption
against alternative clustering rules before any exponent is reported
as final.
"""

import pandas as pd


_REQUIRED_COLUMNS = {"timestamp", "price", "quantity", "side"}


def cluster_metaorders(trades: pd.DataFrame, max_gap_seconds: float) -> pd.DataFrame:
    missing = _REQUIRED_COLUMNS - set(trades.columns)
    if missing:
        raise ValueError(f"trades is missing required column(s): {sorted(missing)}")

    trades = trades.sort_values("timestamp").reset_index(drop=True)

    groups = []
    current = None

    for row in trades.itertuples(index=False):
        if current is None:
            current = _new_group(row)
            continue

        gap = (row.timestamp - current["end"]).total_seconds()
        if row.side == current["side"] and gap <= max_gap_seconds:
            current["end"] = row.timestamp
            current["n_trades"] += 1
            current["total_qty"] += row.quantity
            current["notional"] += row.price * row.quantity
        else:
            groups.append(current)
            current = _new_group(row)

    if current is not None:
        groups.append(current)

    result = pd.DataFrame(groups)
    result["vwap"] = result["notional"] / result["total_qty"]
    return result.drop(columns=["notional"])


def _new_group(row) -> dict:
    return {
        "side": row.side,
        "start": row.timestamp,
        "end": row.timestamp,
        "n_trades": 1,
        "total_qty": row.quantity,
        "notional": row.price * row.quantity,
    }
