import numpy as np
import pandas as pd
from unittest.mock import patch

from scipy.optimize import curve_fit as real_curve_fit

from impact.analysis import bootstrap_alpha, compare_impact_models


def test_bootstrap_alpha_recovers_known_exponent_with_a_tight_ci():
    rng = np.random.default_rng(seed=1)
    n = 500
    q = np.exp(rng.uniform(np.log(1e-4), np.log(1e-1), n))
    log_noise = rng.normal(0, 0.03, n)
    impact = 0.01 * q**0.5 * np.exp(log_noise)
    df = pd.DataFrame({"q_frac": q, "impact": impact})

    result = bootstrap_alpha(df, n_boot=500, seed=0)

    assert abs(result["alpha"] - 0.5) < 0.05
    # The point estimate should lie within its own bootstrap CI.
    assert result["ci_low"] <= result["alpha"] <= result["ci_high"]
    assert 0 < result["ci_high"] - result["ci_low"] < 0.1
    assert result["n_boot_used"] == 500


def test_compare_impact_models_prefers_power_law_when_data_is_power_law():
    rng = np.random.default_rng(seed=1)
    n = 300
    q = np.exp(rng.uniform(np.log(1e-4), np.log(1e-1), n))
    log_noise = rng.normal(0, 0.03, n)
    impact = 0.01 * q**0.5 * np.exp(log_noise)
    df = pd.DataFrame({"q_frac": q, "impact": impact})

    results = compare_impact_models(df)

    assert results["power_law"]["aic"] < results["linear"]["aic"]
    assert results["power_law"]["aic"] < results["log"]["aic"]


def test_compare_impact_models_prefers_linear_when_data_is_linear():
    rng = np.random.default_rng(seed=2)
    n = 300
    q = rng.uniform(1e-2, 1e-1, n)
    noise = rng.normal(0, 0.0002, n)
    impact = 0.5 * q + 0.001 + noise
    df = pd.DataFrame({"q_frac": q, "impact": impact})

    results = compare_impact_models(df)

    assert results["linear"]["aic"] < results["power_law"]["aic"]
    assert results["linear"]["aic"] < results["log"]["aic"]


def test_compare_impact_models_handles_a_model_that_fails_to_converge():
    rng = np.random.default_rng(seed=1)
    n = 300
    q = np.exp(rng.uniform(np.log(1e-4), np.log(1e-1), n))
    log_noise = rng.normal(0, 0.03, n)
    impact = 0.01 * q**0.5 * np.exp(log_noise)
    df = pd.DataFrame({"q_frac": q, "impact": impact})

    call_count = {"n": 0}

    def flaky_curve_fit(func, xdata, ydata, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("Optimal parameters not found")
        return real_curve_fit(func, xdata, ydata, **kwargs)

    with patch("impact.analysis.curve_fit", side_effect=flaky_curve_fit):
        results = compare_impact_models(df)

    failed_models = [name for name, r in results.items() if r["params"] is None]
    assert len(failed_models) == 1
    failed = results[failed_models[0]]
    assert failed["aic"] == float("inf")
    assert "error" in failed

    succeeded_models = [name for name, r in results.items() if r["params"] is not None]
    assert len(succeeded_models) == 2
    for name in succeeded_models:
        assert results[name]["aic"] < float("inf")
