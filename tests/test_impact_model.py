import numpy as np
import pandas as pd
import pytest

from impact.impact_model import add_impact_features, fit_power_law


def test_add_impact_features_signs_impact_toward_trade_direction():
    metaorders = pd.DataFrame(
        {"side": ["buy", "sell"], "vwap": [101.0, 99.0], "total_qty": [10.0, 20.0]}
    )

    result = add_impact_features(metaorders, pre_trade_price=100.0, daily_volume=1000.0)

    # A buy that executes above the pre-trade price, and a sell that
    # executes below it, both count as positive impact in the trade's
    # own direction.
    assert result["impact"].tolist() == pytest.approx([0.01, 0.01])
    assert result["q_frac"].tolist() == pytest.approx([0.01, 0.02])


def test_fit_power_law_recovers_known_exponent_from_synthetic_data():
    rng = np.random.default_rng(seed=0)
    n = 500
    true_alpha = 0.5
    true_const = 0.01

    q_frac = np.exp(rng.uniform(np.log(1e-4), np.log(1e-1), n))
    log_noise = rng.normal(0, 0.05, n)
    abs_impact = true_const * q_frac**true_alpha * np.exp(log_noise)
    sign = rng.choice([-1.0, 1.0], n)

    df = pd.DataFrame({"q_frac": q_frac, "impact": sign * abs_impact})

    result = fit_power_law(df)

    assert result["alpha"] == pytest.approx(true_alpha, abs=0.05)
    assert result["r2"] > 0.8
    assert result["n"] == n


def test_add_impact_features_rejects_nonpositive_pre_trade_price():
    metaorders = pd.DataFrame({"side": ["buy"], "vwap": [101.0], "total_qty": [10.0]})

    with pytest.raises(ValueError, match="pre_trade_price"):
        add_impact_features(metaorders, pre_trade_price=0.0, daily_volume=1000.0)


def test_add_impact_features_rejects_nonpositive_daily_volume():
    metaorders = pd.DataFrame({"side": ["buy"], "vwap": [101.0], "total_qty": [10.0]})

    with pytest.raises(ValueError, match="daily_volume"):
        add_impact_features(metaorders, pre_trade_price=100.0, daily_volume=-5.0)


def test_fit_power_law_raises_clear_error_when_insufficient_rows():
    df = pd.DataFrame({"q_frac": [1e-3], "impact": [0.01]})

    with pytest.raises(ValueError, match="at least 2"):
        fit_power_law(df)
