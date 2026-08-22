"""Downloads and extracts Binance daily aggTrades historical archives
from data.binance.vision (free, no auth, no rate limit).

Only `download_daily_trades` makes a network call — it is a thin,
untested composition of the two pure functions below, which carry the
test coverage.
"""

import io
import zipfile
from pathlib import Path
from typing import Union

import requests

_ARCHIVE_BASE = "https://data.binance.vision/data/spot/daily/aggTrades"


def daily_archive_url(symbol: str, date: str) -> str:
    """Build the data.binance.vision daily aggTrades archive URL.

    `date` is an ISO date string, e.g. "2024-01-15".
    """
    return f"{_ARCHIVE_BASE}/{symbol}/{symbol}-aggTrades-{date}.zip"


def extract_trades_csv(
    zip_bytes: bytes, dest_dir: Union[str, Path], symbol: str, date: str
) -> Path:
    """Extract the single CSV inside a daily aggTrades zip archive to dest_dir.

    Returns the path to the extracted CSV.
    """
    for value, name in [(symbol, "symbol"), (date, "date")]:
        if ".." in value or "/" in value or "\\" in value:
            raise ValueError(f"{name} contains invalid characters: {value!r}")

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{symbol}-aggTrades-{date}.csv"

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(
                f"expected exactly one file in {symbol} {date} archive, found {names}"
            )
        with archive.open(names[0]) as src, open(dest_path, "wb") as dst:
            dst.write(src.read())

    return dest_path


def download_daily_trades(symbol: str, date: str, dest_dir: Union[str, Path]) -> Path:
    """Download and extract one day of aggTrades for `symbol` on `date`."""
    url = daily_archive_url(symbol, date)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return extract_trades_csv(response.content, dest_dir, symbol, date)
