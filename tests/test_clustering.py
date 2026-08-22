import pandas as pd
import pytest

from impact.clustering import cluster_metaorders


def test_cluster_metaorders_merges_same_side_runs_within_gap():
    t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    trades = pd.DataFrame(
        {
            "timestamp": [
                t0,
                t0 + pd.Timedelta(seconds=0.1),
                t0 + pd.Timedelta(seconds=0.3),
                t0 + pd.Timedelta(seconds=5.3),
                t0 + pd.Timedelta(seconds=5.9),
            ],
            "price": [100.0, 101.0, 102.0, 99.0, 98.0],
            "quantity": [1.0, 2.0, 3.0, 4.0, 5.0],
            "side": ["buy", "buy", "buy", "sell", "sell"],
        }
    )

    metaorders = cluster_metaorders(trades, max_gap_seconds=1.0)

    assert len(metaorders) == 2

    buy_order = metaorders.iloc[0]
    assert buy_order["side"] == "buy"
    assert buy_order["n_trades"] == 3
    assert buy_order["total_qty"] == pytest.approx(6.0)
    assert buy_order["vwap"] == pytest.approx((100 * 1 + 101 * 2 + 102 * 3) / 6)
    assert buy_order["start"] == t0
    assert buy_order["end"] == t0 + pd.Timedelta(seconds=0.3)

    sell_order = metaorders.iloc[1]
    assert sell_order["side"] == "sell"
    assert sell_order["n_trades"] == 2
    assert sell_order["total_qty"] == pytest.approx(9.0)
    assert sell_order["vwap"] == pytest.approx((99 * 4 + 98 * 5) / 9)


def test_cluster_metaorders_splits_on_side_change_even_within_gap():
    t0 = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    trades = pd.DataFrame(
        {
            "timestamp": [t0, t0 + pd.Timedelta(seconds=0.1)],
            "price": [100.0, 100.5],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )

    metaorders = cluster_metaorders(trades, max_gap_seconds=1.0)

    assert len(metaorders) == 2
    assert list(metaorders["side"]) == ["buy", "sell"]


def test_cluster_metaorders_raises_on_missing_columns():
    trades = pd.DataFrame(
        {"timestamp": [pd.Timestamp("2024-01-01", tz="UTC")], "price": [100.0]}
    )

    with pytest.raises(ValueError, match="quantity"):
        cluster_metaorders(trades, max_gap_seconds=1.0)
