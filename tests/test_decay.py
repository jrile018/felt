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
            "arrival_price": [100.0, 100.0],
            "price_at_0s": [101.0, 99.0],
            "price_at_60s": [100.5, 99.5],
        }
    )

    curve = compute_impact_decay_curve(metaorders, horizons_seconds=[0, 60])

    assert curve.loc[curve["horizon_seconds"] == 0, "mean_impact"].iloc[0] == pytest.approx(0.01)
    assert curve.loc[curve["horizon_seconds"] == 60, "mean_impact"].iloc[0] == pytest.approx(0.005)
    assert curve.loc[curve["horizon_seconds"] == 0, "n"].iloc[0] == 2


def test_compute_impact_decay_curve_rejects_nonpositive_arrival_price():
    metaorders = pd.DataFrame(
        {"side": ["buy"], "arrival_price": [0.0], "price_at_0s": [101.0]}
    )

    with pytest.raises(ValueError, match="arrival_price"):
        compute_impact_decay_curve(metaorders, horizons_seconds=[0])


def test_compute_impact_decay_curve_raises_when_arrival_price_column_missing():
    metaorders = pd.DataFrame({"side": ["buy"], "price_at_0s": [101.0]})

    with pytest.raises(ValueError, match="arrival_price"):
        compute_impact_decay_curve(metaorders, horizons_seconds=[0])


from unittest.mock import patch

import numpy as np

from impact.decay import fit_decay_kernel


def test_fit_decay_kernel_recovers_known_exponential_parameters():
    true_perm, true_peak, true_tau = 0.002, 0.01, 120.0
    horizons = [0, 30, 60, 120, 240, 480, 900, 1800, 3600]
    horizons_arr = np.array(horizons, dtype=float)
    true_y = true_perm + (true_peak - true_perm) * np.exp(-horizons_arr / true_tau)
    rng = np.random.default_rng(seed=3)
    noise = rng.normal(0, 0.0002, len(horizons))
    decay_curve = pd.DataFrame(
        {"horizon_seconds": horizons, "mean_impact": true_y + noise}
    )

    result = fit_decay_kernel(decay_curve)

    assert result["perm"] == pytest.approx(true_perm, abs=0.001)
    assert result["peak"] == pytest.approx(true_peak, abs=0.001)
    assert result["tau"] == pytest.approx(true_tau, abs=20)
    assert result["r2"] > 0.9


def test_fit_decay_kernel_raises_clear_error_when_insufficient_points():
    decay_curve = pd.DataFrame({"horizon_seconds": [0, 60], "mean_impact": [0.01, 0.005]})

    with pytest.raises(ValueError, match="at least 4"):
        fit_decay_kernel(decay_curve)


def test_fit_decay_kernel_raises_a_clear_error_when_fit_does_not_converge():
    decay_curve = pd.DataFrame(
        {
            "horizon_seconds": [0, 60, 300, 900],
            "mean_impact": [0.01, 0.008, 0.004, 0.002],
        }
    )

    with patch(
        "impact.decay.curve_fit",
        side_effect=RuntimeError("Optimal parameters not found"),
    ):
        with pytest.raises(ValueError, match="did not converge"):
            fit_decay_kernel(decay_curve)


def test_compute_impact_decay_curve_raises_when_side_column_missing():
    metaorders = pd.DataFrame({"arrival_price": [100.0], "price_at_0s": [101.0]})

    with pytest.raises(ValueError, match="side"):
        compute_impact_decay_curve(metaorders, horizons_seconds=[0])


def test_fit_decay_kernel_raises_when_required_columns_missing():
    decay_curve = pd.DataFrame({"horizon_seconds": [0, 60, 300, 900]})  # missing mean_impact

    with pytest.raises(ValueError, match="mean_impact"):
        fit_decay_kernel(decay_curve)


def test_fit_decay_kernel_rejects_a_non_physical_negative_tau():
    decay_curve = pd.DataFrame(
        {
            "horizon_seconds": [0, 60, 300, 900],
            "mean_impact": [0.01, 0.008, 0.004, 0.002],
        }
    )

    with patch(
        "impact.decay.curve_fit",
        return_value=(np.array([0.001, 0.01, -50.0]), None),
    ):
        with pytest.raises(ValueError, match="non-physical"):
            fit_decay_kernel(decay_curve)


from impact.decay import compare_decay_kernels, fit_power_law_kernel


def test_fit_power_law_kernel_recovers_known_parameters():
    horizons = [0, 30, 60, 120, 240, 480, 900, 1800, 3600, 7200]
    h = np.array(horizons, dtype=float)
    true_perm, true_peak, true_t0, true_gamma = 0.002, 0.01, 60.0, 0.6
    true_y = true_perm + (true_peak - true_perm) * (1 + h / true_t0) ** (-true_gamma)
    rng = np.random.default_rng(seed=5)
    decay_curve = pd.DataFrame(
        {"horizon_seconds": horizons, "mean_impact": true_y + rng.normal(0, 0.0002, len(h))}
    )

    result = fit_power_law_kernel(decay_curve)

    assert result["perm"] == pytest.approx(true_perm, abs=0.001)
    assert result["peak"] == pytest.approx(true_peak, abs=0.001)
    assert result["t0"] == pytest.approx(true_t0, abs=50)
    assert result["gamma"] == pytest.approx(true_gamma, abs=0.3)
    assert result["r2"] > 0.9


def test_fit_power_law_kernel_raises_clear_error_when_insufficient_points():
    decay_curve = pd.DataFrame(
        {"horizon_seconds": [0, 60, 300, 900], "mean_impact": [0.01, 0.008, 0.004, 0.002]}
    )

    with pytest.raises(ValueError, match="at least 5"):
        fit_power_law_kernel(decay_curve)


def test_compare_decay_kernels_prefers_power_law_when_data_is_power_law():
    horizons = [0, 30, 60, 120, 240, 480, 900, 1800, 3600, 7200]
    h = np.array(horizons, dtype=float)
    true_perm, true_peak, true_t0, true_gamma = 0.002, 0.01, 60.0, 0.6
    true_y = true_perm + (true_peak - true_perm) * (1 + h / true_t0) ** (-true_gamma)
    rng = np.random.default_rng(seed=5)
    decay_curve = pd.DataFrame(
        {"horizon_seconds": horizons, "mean_impact": true_y + rng.normal(0, 0.0002, len(h))}
    )

    results = compare_decay_kernels(decay_curve)

    assert results["power_law"]["aicc"] < results["exponential"]["aicc"]
    assert results["power_law"]["params"] is not None
    assert results["exponential"]["params"] is not None


def test_compare_decay_kernels_prefers_exponential_when_data_is_exponential():
    horizons = [0, 30, 60, 120, 240, 480, 900, 1800, 3600, 7200]
    h = np.array(horizons, dtype=float)
    true_perm, true_peak, true_tau = 0.002, 0.01, 120.0
    true_y = true_perm + (true_peak - true_perm) * np.exp(-h / true_tau)
    rng = np.random.default_rng(seed=6)
    decay_curve = pd.DataFrame(
        {"horizon_seconds": horizons, "mean_impact": true_y + rng.normal(0, 0.0002, len(h))}
    )

    results = compare_decay_kernels(decay_curve)

    assert results["exponential"]["aicc"] < results["power_law"]["aicc"]


def test_compare_decay_kernels_degrades_gracefully_when_power_law_aicc_is_undefined():
    # Exactly 5 points: fit_power_law_kernel's own guard (>=5) lets the
    # curve_fit succeed, but AICc with n_params=4 needs n >= 6.
    decay_curve = pd.DataFrame(
        {
            "horizon_seconds": [0, 60, 300, 900, 1800],
            "mean_impact": [0.01, 0.008, 0.005, 0.003, 0.0025],
        }
    )

    results = compare_decay_kernels(decay_curve)

    assert results["power_law"]["aicc"] == float("inf")
    assert results["power_law"]["params"] is None
    assert results["power_law"]["error"] is not None
    # Exponential (n_params=3) is fine at n=5: 5-3-1=1 > 0.
    assert results["exponential"]["aicc"] < float("inf")


def test_compare_decay_kernels_degrades_gracefully_when_exponential_aicc_is_undefined():
    # Exactly 4 points: fit_decay_kernel's own guard (>=4) lets that fit
    # succeed, but AICc with n_params=3 needs n >= 5.
    decay_curve = pd.DataFrame(
        {
            "horizon_seconds": [0, 60, 300, 900],
            "mean_impact": [0.01, 0.008, 0.005, 0.003],
        }
    )

    results = compare_decay_kernels(decay_curve)

    assert results["exponential"]["aicc"] == float("inf")
    assert results["exponential"]["params"] is None
    assert results["exponential"]["error"] is not None
    # Power-law never even attempts a fit at n=4 (its own guard requires >=5).
    assert results["power_law"]["aicc"] == float("inf")
    assert results["power_law"]["params"] is None
