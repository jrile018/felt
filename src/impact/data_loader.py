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


def load_agg_trades(csv_path: str) -> pd.DataFrame:
    """Load a Binance aggTrades CSV into a standard trade DataFrame.

    Returns columns: timestamp (UTC), price, quantity, side ('buy'/'sell',
    the taker's side). is_buyer_maker=True means the buyer was passive,
    so the taker sold -> side='sell'.
    """
    raw = pd.read_csv(csv_path, header=None)
    raw = raw.iloc[:, : len(_COLUMNS)]
    raw.columns = _COLUMNS

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                raw["transact_time"].astype("int64"), unit="ms", utc=True
            ),
            "price": raw["price"].astype(float),
            "quantity": raw["quantity"].astype(float),
            "side": np.where(raw["is_buyer_maker"].astype(bool), "sell", "buy"),
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)
