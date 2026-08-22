import pandas as pd
import pytest

from impact.data_loader import load_agg_trades


def test_load_agg_trades_parses_binance_format(tmp_path):
    # Binance aggTrades CSV: no header. Columns:
    # agg_trade_id, price, quantity, first_trade_id, last_trade_id,
    # transact_time (ms epoch), is_buyer_maker
    csv_content = (
        "1,100.5,0.01,1,1,1700000000000,True\n"
        "2,100.6,0.02,2,2,1700000000500,False\n"
        "3,100.4,0.03,3,3,1700000001000,True\n"
    )
    path = tmp_path / "trades.csv"
    path.write_text(csv_content)

    df = load_agg_trades(str(path))

    # is_buyer_maker=True means the buyer was passive -> the taker sold.
    assert list(df["side"]) == ["sell", "buy", "sell"]
    assert df["price"].tolist() == pytest.approx([100.5, 100.6, 100.4])
    assert df["quantity"].tolist() == pytest.approx([0.01, 0.02, 0.03])
    assert df["timestamp"].is_monotonic_increasing
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_load_agg_trades_tolerates_extra_trailing_column(tmp_path):
    # Newer Binance archives add an 8th "is_best_match" column.
    csv_content = "1,100.5,0.01,1,1,1700000000000,True,True\n"
    path = tmp_path / "trades.csv"
    path.write_text(csv_content)

    df = load_agg_trades(str(path))

    assert len(df) == 1
    assert df["side"].iloc[0] == "sell"


def test_load_agg_trades_parses_lowercase_boolean_strings(tmp_path):
    csv_content = (
        "1,100.5,0.01,1,1,1700000000000,true\n"
        "2,100.6,0.02,2,2,1700000000500,false\n"
    )
    path = tmp_path / "trades.csv"
    path.write_text(csv_content)

    df = load_agg_trades(str(path))

    assert list(df["side"]) == ["sell", "buy"]


def test_load_agg_trades_detects_microsecond_timestamps(tmp_path):
    # Binance migrated aggTrades transact_time from millisecond- to
    # microsecond-epoch precision for many symbols/archives during 2025.
    # Microsecond values are ~1000x larger (16 digits vs. 13) -- verify
    # they're detected and parsed correctly rather than silently
    # misinterpreted as milliseconds (which lands ~55,000 years in the
    # future and corrupts every downstream timestamp comparison).
    csv_content = (
        "1,100.5,0.01,1,1,1700000000000000,True\n"
        "2,100.6,0.02,2,2,1700000000500000,False\n"
        "3,100.4,0.03,3,3,1700000001000000,True\n"
    )
    path = tmp_path / "trades.csv"
    path.write_text(csv_content)

    df = load_agg_trades(str(path))

    assert df["timestamp"].iloc[0] == pd.Timestamp("2023-11-14 22:13:20", tz="UTC")
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].dt.year.max() < 2100
