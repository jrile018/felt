import pandas as pd
import pytest

from impact.decay import attach_post_trade_prices, compute_impact_decay_curve


def test_attach_post_trade_prices_finds_latest_price_at_or_before_each_horizon():
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    prices = pd.DataFrame(
        {
            "timestamp": [t0 + pd.Timedelta(seconds=i) for i in range(1000)],
            "price": [100.0 + 0.001 * i for i in range(1000)],
        }
    )
    metaorders = pd.DataFrame(
        {
            "side": ["buy", "sell"],
            "end": [
                t0 + pd.Timedelta(seconds=100.4),
                t0 + pd.Timedelta(seconds=500.7),
            ],
        }
    )

    result = attach_post_trade_prices(metaorders, prices, [0, 10, 60])

    assert result["price_at_0s"].iloc[0] == pytest.approx(100.1)
    assert result["price_at_10s"].iloc[0] == pytest.approx(100.11)
    assert result["price_at_60s"].iloc[0] == pytest.approx(100.16)
    assert result["price_at_0s"].iloc[1] == pytest.approx(100.5)
    assert result["price_at_60s"].iloc[1] == pytest.approx(100.56)


def test_attach_post_trade_prices_rejects_negative_horizons():
    metaorders = pd.DataFrame({"side": ["buy"], "end": [pd.Timestamp.now(tz="UTC")]})
    prices = pd.DataFrame({"timestamp": [pd.Timestamp.now(tz="UTC")], "price": [100.0]})

    with pytest.raises(ValueError, match="horizons_seconds"):
        attach_post_trade_prices(metaorders, prices, [-5])


def test_compute_impact_decay_curve_averages_signed_impact_per_horizon():
    metaorders = pd.DataFrame(
        {
            "side": ["buy", "sell"],
            "price_at_0s": [101.0, 99.0],
            "price_at_60s": [100.5, 99.5],
        }
    )

    curve = compute_impact_decay_curve(
        metaorders, pre_trade_price=100.0, horizons_seconds=[0, 60]
    )

    assert curve.loc[curve["horizon_seconds"] == 0, "mean_impact"].iloc[0] == pytest.approx(0.01)
    assert curve.loc[curve["horizon_seconds"] == 60, "mean_impact"].iloc[0] == pytest.approx(0.005)
    assert curve.loc[curve["horizon_seconds"] == 0, "n"].iloc[0] == 2


def test_compute_impact_decay_curve_rejects_nonpositive_pre_trade_price():
    metaorders = pd.DataFrame({"side": ["buy"], "price_at_0s": [101.0]})

    with pytest.raises(ValueError, match="pre_trade_price"):
        compute_impact_decay_curve(metaorders, pre_trade_price=0.0, horizons_seconds=[0])
