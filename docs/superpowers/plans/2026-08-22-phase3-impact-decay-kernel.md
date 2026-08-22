# Phase 3 Impact Decay Kernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and unit-test the permanent/transient impact decomposition — trace what price actually does *after* a metaorder completes, average that into an empirical decay curve, and fit the exponential kernel `I(t) = perm + (peak - perm)*exp(-t/tau)` to it. This is the piece Phase 4 needs to test Gatheral's no-dynamic-arbitrage constraint.

**Architecture:** One new module, `src/impact/decay.py`, split across two tasks. Task 1 builds the empirical side: `attach_post_trade_prices` (an as-of price lookup at several post-trade horizons, via `pandas.merge_asof`) and `compute_impact_decay_curve` (averages signed impact across metaorders at each horizon). Task 2 builds the model-fitting side on top: `fit_decay_kernel`, a nonlinear least-squares fit of the exponential decay model. Both tasks are validated against synthetic data with known ground truth — the merge_asof lookup logic and the exponential-recovery numbers below were run and verified before this plan was written, not just derived on paper.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy (`curve_fit`), pytest.

**Spec:** `docs/PROJECT.md`

## Global Constraints

- No paid data, no paid compute.
- This is a pure library module — no file I/O, no network calls, fully offline-testable.
- Every public function validates its inputs and raises `ValueError` with a message naming the bad value/condition, per the pattern established in Phase 2's hardening pass (`data_loader.py`, `clustering.py`, `impact_model.py`) — do not let a raw pandas `KeyError` or scipy `RuntimeError` surface uncaught.

---

### Task 1: Post-trade price attachment and empirical decay curve

**Files:**
- Create: `src/impact/decay.py`
- Test: `tests/test_decay.py`

**Interfaces:**
- Produces: `impact.decay.attach_post_trade_prices(metaorders: pandas.DataFrame, prices: pandas.DataFrame, horizons_seconds: list) -> pandas.DataFrame` — `metaorders` needs columns `end` (tz-aware timestamp) and `side`; `prices` needs columns `timestamp` (tz-aware, any order) and `price`. Returns `metaorders` with one added column per horizon, named `price_at_{h:g}s`.
- Produces: `impact.decay.compute_impact_decay_curve(metaorders_with_post_prices: pandas.DataFrame, pre_trade_price: float, horizons_seconds: list) -> pandas.DataFrame` — columns `horizon_seconds`, `mean_impact`, `std_impact`, `n`. Consumes the shape `attach_post_trade_prices` produces (the `price_at_{h:g}s` columns), plus `side`.

- [ ] **Step 1: Write the failing tests**

`tests/test_decay.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_decay.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact.decay'`

- [ ] **Step 3: Implement the module (first half)**

`src/impact/decay.py`:
```python
"""Empirical post-trade impact-decay curve construction and exponential
kernel fitting: I(t) = perm + (peak - perm) * exp(-t / tau).

Builds on top of metaorders (impact.clustering.cluster_metaorders output)
and a continuous price tape to trace how price behaves *after* a
metaorder completes -- the transient/permanent impact decomposition
underlying the propagator models this project is testing.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

_REQUIRED_METAORDER_COLUMNS = {"end", "side"}
_REQUIRED_PRICE_COLUMNS = {"timestamp", "price"}


def attach_post_trade_prices(
    metaorders: pd.DataFrame, prices: pd.DataFrame, horizons_seconds: list
) -> pd.DataFrame:
    """For each metaorder, look up the most recent known price at
    metaorder['end'] + h seconds, for each horizon h in horizons_seconds.

    Adds one column per horizon, named f"price_at_{h:g}s". A horizon
    landing before the first available price tick yields NaN for that
    row/column (nothing to look up), which downstream aggregation
    (compute_impact_decay_curve) skips via pandas' default skipna mean.
    """
    missing_meta = _REQUIRED_METAORDER_COLUMNS - set(metaorders.columns)
    if missing_meta:
        raise ValueError(
            f"metaorders is missing required column(s): {sorted(missing_meta)}"
        )
    missing_prices = _REQUIRED_PRICE_COLUMNS - set(prices.columns)
    if missing_prices:
        raise ValueError(
            f"prices is missing required column(s): {sorted(missing_prices)}"
        )
    if any(h < 0 for h in horizons_seconds):
        raise ValueError(f"horizons_seconds must all be >= 0, got {horizons_seconds}")

    result = metaorders.copy().reset_index(drop=True)
    prices_sorted = prices.sort_values("timestamp").reset_index(drop=True)

    for h in horizons_seconds:
        lookup = pd.DataFrame(
            {"timestamp": result["end"] + pd.to_timedelta(h, unit="s")}
        )
        merged = pd.merge_asof(
            lookup, prices_sorted, on="timestamp", direction="backward"
        )
        result[f"price_at_{h:g}s"] = merged["price"].to_numpy()

    return result


def compute_impact_decay_curve(
    metaorders_with_post_prices: pd.DataFrame,
    pre_trade_price: float,
    horizons_seconds: list,
) -> pd.DataFrame:
    """Average signed relative impact across metaorders, at each horizon.

    Returns columns: horizon_seconds, mean_impact, std_impact, n.
    """
    if pre_trade_price <= 0:
        raise ValueError(f"pre_trade_price must be positive, got {pre_trade_price}")

    sign = np.where(metaorders_with_post_prices["side"] == "buy", 1.0, -1.0)

    rows = []
    for h in horizons_seconds:
        col = f"price_at_{h:g}s"
        if col not in metaorders_with_post_prices.columns:
            raise ValueError(
                f"metaorders_with_post_prices is missing column '{col}' "
                f"for horizon {h} -- run attach_post_trade_prices first"
            )
        impact = (
            sign
            * (metaorders_with_post_prices[col] - pre_trade_price)
            / pre_trade_price
        )
        rows.append(
            {
                "horizon_seconds": h,
                "mean_impact": impact.mean(),
                "std_impact": impact.std(),
                "n": int(impact.notna().sum()),
            }
        )

    return pd.DataFrame(rows)
```
(`fit_decay_kernel` and its helper `_decay_model` are added in Task 2 — do not add them yet.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_decay.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/impact/decay.py tests/test_decay.py
git commit -m "feat: add post-trade price attachment and impact decay curve"
```

---

### Task 2: Exponential decay kernel fitting

**Files:**
- Modify: `src/impact/decay.py`
- Test: `tests/test_decay.py` (add tests)

**Interfaces:**
- Consumes: a decay-curve DataFrame shaped like `compute_impact_decay_curve`'s output — columns `horizon_seconds`, `mean_impact`.
- Produces: `impact.decay.fit_decay_kernel(decay_curve: pandas.DataFrame) -> dict` — `{"perm": float, "peak": float, "tau": float, "r2": float}`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_decay.py`:
```python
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
```
(`pd` and `pytest` are already imported at the top of `tests/test_decay.py` from Task 1 — don't re-import them.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_decay.py -v`
Expected: the 3 new tests FAIL with `ImportError: cannot import name 'fit_decay_kernel' from 'impact.decay'`. The 4 existing tests still PASS.

- [ ] **Step 3: Add the kernel fit to `src/impact/decay.py`**

Append to the end of `src/impact/decay.py`:
```python
def _decay_model(t, perm, peak, tau):
    return perm + (peak - perm) * np.exp(-t / tau)


def fit_decay_kernel(decay_curve: pd.DataFrame) -> dict:
    """Fit I(t) = perm + (peak - perm) * exp(-t / tau) to an empirical
    decay curve (output of compute_impact_decay_curve) via nonlinear
    least squares.

    Returns {"perm": float, "peak": float, "tau": float, "r2": float}.
    perm is the estimated permanent impact (t -> infinity); peak is the
    estimated impact immediately after the metaorder completes (t = 0);
    tau is the exponential decay time constant, in the same time units
    as horizon_seconds.
    """
    if len(decay_curve) < 4:
        raise ValueError(
            f"fit_decay_kernel needs at least 4 horizon points to fit 3 "
            f"parameters with a spare degree of freedom, got {len(decay_curve)}"
        )

    t = decay_curve["horizon_seconds"].to_numpy(dtype=float)
    y = decay_curve["mean_impact"].to_numpy(dtype=float)

    peak0 = y[np.argmin(t)]
    perm0 = y[np.argmax(t)]
    positive_t = t[t > 0]
    tau0 = max(float(positive_t.min()), 1.0) if len(positive_t) else 1.0

    try:
        params, _ = curve_fit(
            _decay_model, t, y, p0=[perm0, peak0, tau0], maxfev=10000
        )
    except RuntimeError as exc:
        raise ValueError(f"decay kernel fit did not converge: {exc}") from exc

    perm, peak, tau = params
    fitted = _decay_model(t, *params)
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"perm": perm, "peak": peak, "tau": tau, "r2": r2}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_decay.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: PASS (26 tests total: 19 from Phases 1-2 plus 7 from this plan)

- [ ] **Step 6: Commit**

```bash
git add src/impact/decay.py tests/test_decay.py
git commit -m "feat: add exponential decay kernel fitting"
```

---

## What happens after this plan

This module estimates *an* exponential decay kernel from an empirical decay curve — it does not yet test whether that kernel is consistent with Gatheral's no-dynamic-arbitrage constraint (that's Phase 4, which needs this module's output plus `impact_model.fit_power_law`'s exponent), and it does not yet run against real data (that needs the Phase 2 pilot: real trades clustered into metaorders, a real price tape built from the same trade data or a finer OHLC series, both fed through `attach_post_trade_prices`). Both are explicit next steps, not silently skipped here.
