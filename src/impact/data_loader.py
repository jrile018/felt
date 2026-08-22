"""Parses Binance `aggTrades` historical CSV dumps (data.binance.vision)
into a standardized trade DataFrame. No network access — callers fetch
the CSV separately."""

import numpy as np
import pandas as pd

_COLUMNS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
]


_MICROSECOND_THRESHOLD = 1e14
# Binance's aggTrades transact_time was millisecond-epoch historically but
# migrated to microsecond-epoch precision for many symbols/archives during
# 2025. A millisecond epoch timestamp for any real trading date is well
# under 1e14 (13 digits); the equivalent microsecond timestamp is ~1000x
# larger (16 digits), comfortably over it. Misparsing microseconds as
# milliseconds lands the date tens of thousands of years in the future.


def _detect_time_unit(transact_time: pd.Series) -> str:
    if len(transact_time) == 0:
        return "ms"
    return "us" if int(transact_time.iloc[0]) >= _MICROSECOND_THRESHOLD else "ms"


def load_agg_trades(csv_path: str) -> pd.DataFrame:
    """Load a Binance aggTrades CSV into a standard trade DataFrame.

    Returns columns: timestamp (UTC), price, quantity, side ('buy'/'sell',
    the taker's side). is_buyer_maker=True means the buyer was passive,
    so the taker sold -> side='sell'.

    is_buyer_maker is read explicitly as a string and compared
    case-insensitively, rather than relying on pandas' implicit
    True/False-string-to-bool inference during read_csv.

    transact_time's unit (milliseconds vs. microseconds) is auto-detected
    per file via _detect_time_unit -- see its docstring.
    """
    raw = pd.read_csv(csv_path, header=None, dtype={6: str})
    raw = raw.iloc[:, : len(_COLUMNS)]
    raw.columns = _COLUMNS

    is_buyer_maker = (
        raw["is_buyer_maker"].astype(str).str.strip().str.lower() == "true"
    )

    transact_time = raw["transact_time"].astype("int64")
    unit = _detect_time_unit(transact_time)

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(transact_time, unit=unit, utc=True),
            "price": raw["price"].astype(float),
            "quantity": raw["quantity"].astype(float),
            "side": np.where(is_buyer_maker, "sell", "buy"),
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)
