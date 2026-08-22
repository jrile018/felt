# Phase 2 Real-Data Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden Phase 1's engine against real (messy) data per its final review's own recommendations, add a Binance historical-archive fetcher, and add bootstrap-CI + AIC model-comparison analysis on top of the exponent fit — all unit-tested offline, so the engine is ready to point at real Binance history without live network calls in the test suite itself.

**Architecture:** Three independent-but-sequenced pieces. Task 1 hardens the three existing `src/impact/` modules with the guard clauses Phase 1's final review flagged as Phase 2 prerequisites (no new files). Task 2 adds `src/impact/fetch.py` — pure URL-construction and zip-extraction logic, with the actual network call isolated in a thin, untested wrapper function. Task 3 adds `src/impact/analysis.py` — bootstrap confidence intervals on the fitted exponent, and AIC-based comparison of power-law vs. linear vs. logarithmic functional forms, both built on top of Task 1's hardened `fit_power_law`.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy (`curve_fit`), requests, pytest.

**Spec:** `docs/PROJECT.md`

## Global Constraints

- No paid data, no paid compute. The only network call anywhere in `src/impact/` is `fetch.download_daily_trades`, which hits `data.binance.vision` (free, no auth, no rate limit).
- `data/` is gitignored — raw market data is never committed, only code and small synthetic/local fixtures used inline in tests.
- Every test in this plan runs offline. `fetch.py`'s network-calling function is deliberately excluded from the test suite (see Task 2) — its two pure helper functions carry the test coverage instead.
- Real Binance daily aggTrades archives run 3–20 MB compressed depending on the asset (confirmed empirically: BTCUSDT ≈ 17.8 MB/day, SOLUSDT ≈ 3.3 MB/day). A full 6–12 month, 5-asset pull is tens of gigabytes and is explicitly **out of scope for this plan** — it happens afterward, manually, once this code exists and a small pilot has validated it end-to-end.

---

### Task 1: Harden the engine against real data

**Files:**
- Modify: `src/impact/data_loader.py`
- Modify: `src/impact/clustering.py`
- Modify: `src/impact/impact_model.py`
- Test: `tests/test_data_loader.py` (add one test)
- Test: `tests/test_clustering.py` (add one test)
- Test: `tests/test_impact_model.py` (add three tests)

**Interfaces:**
- No signature changes to any existing function. `load_agg_trades`, `cluster_metaorders`, `add_impact_features`, and `fit_power_law` keep the exact signatures and return shapes from Phase 1 — this task only adds input validation and makes the boolean parsing explicit.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_data_loader.py`:
```python
def test_load_agg_trades_parses_lowercase_boolean_strings(tmp_path):
    csv_content = (
        "1,100.5,0.01,1,1,1700000000000,true\n"
        "2,100.6,0.02,2,2,1700000000500,false\n"
    )
    path = tmp_path / "trades.csv"
    path.write_text(csv_content)

    df = load_agg_trades(str(path))

    assert list(df["side"]) == ["sell", "buy"]
```

Append to `tests/test_clustering.py`:
```python
def test_cluster_metaorders_raises_on_missing_columns():
    trades = pd.DataFrame(
        {"timestamp": [pd.Timestamp("2024-01-01", tz="UTC")], "price": [100.0]}
    )

    with pytest.raises(ValueError, match="quantity"):
        cluster_metaorders(trades, max_gap_seconds=1.0)
```

Append to `tests/test_impact_model.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: the 5 new tests FAIL (the lowercase-boolean test fails because current parsing only handles `"True"`/`"False"`; the missing-columns test fails because `cluster_metaorders` currently raises a bare `KeyError` from pandas, not the expected `ValueError` with "quantity" in the message; the three impact_model tests fail because no validation exists yet — the non-positive-price/volume calls silently succeed instead of raising, and the insufficient-rows call raises a numpy `LinAlgError`/`TypeError`, not a `ValueError` mentioning "at least 2"). The 6 existing tests still PASS.

- [ ] **Step 3: Make the boolean parsing explicit in `data_loader.py`**

Replace the body of `load_agg_trades` in `src/impact/data_loader.py`:
```python
def load_agg_trades(csv_path: str) -> pd.DataFrame:
    """Load a Binance aggTrades CSV into a standard trade DataFrame.

    Returns columns: timestamp (UTC), price, quantity, side ('buy'/'sell',
    the taker's side). is_buyer_maker=True means the buyer was passive,
    so the taker sold -> side='sell'.

    is_buyer_maker is read explicitly as a string and compared
    case-insensitively, rather than relying on pandas' implicit
    True/False-string-to-bool inference during read_csv.
    """
    raw = pd.read_csv(csv_path, header=None, dtype={6: str})
    raw = raw.iloc[:, : len(_COLUMNS)]
    raw.columns = _COLUMNS

    is_buyer_maker = (
        raw["is_buyer_maker"].astype(str).str.strip().str.lower() == "true"
    )

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                raw["transact_time"].astype("int64"), unit="ms", utc=True
            ),
            "price": raw["price"].astype(float),
            "quantity": raw["quantity"].astype(float),
            "side": np.where(is_buyer_maker, "sell", "buy"),
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)
```
(Only the `dtype={6: str}` argument to `read_csv` and the `is_buyer_maker` line changed — everything else is identical to Phase 1.)

- [ ] **Step 4: Add column validation to `cluster_metaorders` in `src/impact/clustering.py`**

Add above the function definition:
```python
_REQUIRED_COLUMNS = {"timestamp", "price", "quantity", "side"}
```

Add as the first lines inside `cluster_metaorders`, before the existing `trades = trades.sort_values(...)` line:
```python
    missing = _REQUIRED_COLUMNS - set(trades.columns)
    if missing:
        raise ValueError(f"trades is missing required column(s): {sorted(missing)}")

```

- [ ] **Step 5: Add validation to `impact_model.py`**

Add as the first lines inside `add_impact_features`, before `df = metaorders.copy()`:
```python
    if pre_trade_price <= 0:
        raise ValueError(f"pre_trade_price must be positive, got {pre_trade_price}")
    if daily_volume <= 0:
        raise ValueError(f"daily_volume must be positive, got {daily_volume}")

```

Add as the first lines inside `fit_power_law`, replacing the existing `d = df[...]` line with:
```python
    d = df[(df["q_frac"] > min_q_frac) & (df["impact"] != 0)]
    if len(d) < 2:
        raise ValueError(
            f"fit_power_law needs at least 2 non-degenerate rows after filtering "
            f"(q_frac > {min_q_frac} and impact != 0), got {len(d)}"
        )

```
(The rest of `fit_power_law`'s body — the `x = np.log(...)` line onward — is unchanged.)

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: PASS (11 tests: the 6 from Phase 1 plus the 5 new ones)

- [ ] **Step 7: Commit**

```bash
git add src/impact/data_loader.py src/impact/clustering.py src/impact/impact_model.py tests/test_data_loader.py tests/test_clustering.py tests/test_impact_model.py
git commit -m "feat: harden engine with input validation for real data"
```

---

### Task 2: Binance daily archive fetcher

**Files:**
- Create: `src/impact/fetch.py`
- Test: `tests/test_fetch.py`

**Interfaces:**
- Produces: `impact.fetch.daily_archive_url(symbol: str, date: str) -> str` — pure, no I/O.
- Produces: `impact.fetch.extract_trades_csv(zip_bytes: bytes, dest_dir, symbol: str, date: str) -> pathlib.Path` — pure except for writing the extracted file to `dest_dir`; no network.
- Produces: `impact.fetch.download_daily_trades(symbol: str, date: str, dest_dir) -> pathlib.Path` — the only function in this codebase that makes a network call. Not covered by this task's tests; composes the two functions above.

- [ ] **Step 1: Write the failing tests**

`tests/test_fetch.py`:
```python
import io
import zipfile

import pytest

from impact.fetch import daily_archive_url, extract_trades_csv


def test_daily_archive_url_matches_binance_archive_layout():
    url = daily_archive_url("BTCUSDT", "2024-01-15")

    assert url == (
        "https://data.binance.vision/data/spot/daily/aggTrades/"
        "BTCUSDT/BTCUSDT-aggTrades-2024-01-15.zip"
    )


def test_extract_trades_csv_writes_the_zipped_csv_to_dest_dir(tmp_path):
    inner_content = b"1,100.5,0.01,1,1,1700000000000,True\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("BTCUSDT-aggTrades-2024-01-15.csv", inner_content)

    dest_path = extract_trades_csv(
        buffer.getvalue(), tmp_path, symbol="BTCUSDT", date="2024-01-15"
    )

    assert dest_path == tmp_path / "BTCUSDT-aggTrades-2024-01-15.csv"
    assert dest_path.read_bytes() == inner_content


def test_extract_trades_csv_rejects_archive_with_unexpected_file_count(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", b"1\n")
        archive.writestr("b.csv", b"2\n")

    with pytest.raises(ValueError, match="expected exactly one file"):
        extract_trades_csv(
            buffer.getvalue(), tmp_path, symbol="BTCUSDT", date="2024-01-15"
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fetch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact.fetch'`

- [ ] **Step 3: Implement the fetcher**

`src/impact/fetch.py`:
```python
"""Downloads and extracts Binance daily aggTrades historical archives
from data.binance.vision (free, no auth, no rate limit).

Only `download_daily_trades` makes a network call — it is a thin,
untested composition of the two pure functions below, which carry the
test coverage.
"""

import io
import zipfile
from pathlib import Path

import requests

_ARCHIVE_BASE = "https://data.binance.vision/data/spot/daily/aggTrades"


def daily_archive_url(symbol: str, date: str) -> str:
    """Build the data.binance.vision daily aggTrades archive URL.

    `date` is an ISO date string, e.g. "2024-01-15".
    """
    return f"{_ARCHIVE_BASE}/{symbol}/{symbol}-aggTrades-{date}.zip"


def extract_trades_csv(
    zip_bytes: bytes, dest_dir, symbol: str, date: str
) -> Path:
    """Extract the single CSV inside a daily aggTrades zip archive to dest_dir.

    Returns the path to the extracted CSV.
    """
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


def download_daily_trades(symbol: str, date: str, dest_dir) -> Path:
    """Download and extract one day of aggTrades for `symbol` on `date`."""
    url = daily_archive_url(symbol, date)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return extract_trades_csv(response.content, dest_dir, symbol, date)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fetch.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/impact/fetch.py tests/test_fetch.py
git commit -m "feat: add Binance daily archive fetcher"
```

---

### Task 3: Bootstrap confidence intervals + AIC model comparison

**Files:**
- Create: `src/impact/analysis.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Consumes: `impact.impact_model.fit_power_law` (from Task 1's hardened version) and a DataFrame shaped like `add_impact_features`'s output — columns `q_frac`, `impact`.
- Produces: `impact.analysis.bootstrap_alpha(df, n_boot: int = 1000, seed: int = 0, min_q_frac: float = 1e-6) -> dict` — `{"alpha": float, "ci_low": float, "ci_high": float, "n_boot_used": int}`.
- Produces: `impact.analysis.compare_impact_models(df, min_q_frac: float = 1e-6) -> dict` — `{"power_law": {"aic": float, "params": dict}, "linear": {...}, "log": {...}}`.

- [ ] **Step 1: Write the failing tests**

`tests/test_analysis.py`:
```python
import numpy as np
import pandas as pd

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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_analysis.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact.analysis'`

- [ ] **Step 3: Implement bootstrap CI and AIC model comparison**

`src/impact/analysis.py`:
```python
"""Bootstrap confidence intervals and functional-form comparison for
the fitted price-impact exponent, built on top of impact_model.

compare_impact_models fits all three candidate functional forms
(power law, linear, logarithmic) by nonlinear least squares directly
to the raw |impact| vs q_frac data — not to logged data for some
models and raw data for others — so their residuals live in the same
space and their AIC values are directly comparable.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from impact.impact_model import fit_power_law


def bootstrap_alpha(
    df: pd.DataFrame, n_boot: int = 1000, seed: int = 0, min_q_frac: float = 1e-6
) -> dict:
    """Bootstrap a confidence interval on the fitted power-law exponent.

    Resamples metaorders (rows of `df`) with replacement `n_boot` times,
    refits `fit_power_law` on each resample, and reports the 2.5th/97.5th
    percentiles of the resulting alpha distribution alongside the point
    estimate from the full sample. Resamples that don't survive
    `fit_power_law`'s own row-count guard are skipped, not counted.
    """
    point = fit_power_law(df, min_q_frac=min_q_frac)

    rng = np.random.default_rng(seed)
    n = len(df)
    alphas = []
    for _ in range(n_boot):
        sample = df.iloc[rng.integers(0, n, size=n)]
        try:
            alphas.append(fit_power_law(sample, min_q_frac=min_q_frac)["alpha"])
        except ValueError:
            continue

    alphas = np.array(alphas)
    return {
        "alpha": point["alpha"],
        "ci_low": np.percentile(alphas, 2.5),
        "ci_high": np.percentile(alphas, 97.5),
        "n_boot_used": len(alphas),
    }


def _power_law(q, c, alpha):
    return c * q**alpha


def _linear(q, a, b):
    return a * q + b


def _log(q, a, b):
    return a * np.log(q) + b


_MODELS = {
    "power_law": (_power_law, [1.0, 0.5], ["const", "alpha"]),
    "linear": (_linear, [1.0, 0.0], ["slope", "intercept"]),
    "log": (_log, [1.0, 0.0], ["slope", "intercept"]),
}


def compare_impact_models(df: pd.DataFrame, min_q_frac: float = 1e-6) -> dict:
    """Compare power-law, linear, and logarithmic functional forms for
    |impact| vs q_frac, all fit by nonlinear least squares to the same
    (raw, not logged) response variable so their AIC values are
    directly comparable. Lower AIC is the better-supported model.
    """
    d = df[(df["q_frac"] > min_q_frac) & (df["impact"] != 0)]
    if len(d) < 3:
        raise ValueError(
            f"compare_impact_models needs at least 3 non-degenerate rows, got {len(d)}"
        )

    q = d["q_frac"].to_numpy()
    y = d["impact"].abs().to_numpy()

    results = {}
    for name, (func, p0, param_names) in _MODELS.items():
        params, _ = curve_fit(func, q, y, p0=p0, maxfev=10000)
        residuals = y - func(q, *params)
        results[name] = {
            "aic": _aic(residuals, n_params=len(params)),
            "params": dict(zip(param_names, params)),
        }

    return results


def _aic(residuals: np.ndarray, n_params: int) -> float:
    """AIC for an OLS-equivalent fit, assuming Gaussian residuals:
    AIC = n*log(RSS/n) + 2k.
    """
    n = len(residuals)
    rss = np.sum(residuals**2)
    return n * np.log(rss / n) + 2 * n_params
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_analysis.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: PASS (17 tests total: 11 from Task 1 plus 3 from Task 2 plus 3 from Task 3)

- [ ] **Step 6: Commit**

```bash
git add src/impact/analysis.py tests/test_analysis.py
git commit -m "feat: add bootstrap CI and AIC model comparison"
```

---

## What happens after this plan

With the engine hardened and the fetcher and analysis code tested offline, the remaining Phase 2 work is a real, live run — not more unit-testable library code:

1. A short pilot: fetch a handful of days of real BTCUSDT `aggTrades` (≈18 MB/day, confirmed against the live archive), run it through `load_agg_trades → cluster_metaorders → add_impact_features → bootstrap_alpha / compare_impact_models`, and sanity-check the output against real market microstructure (does α come out anywhere near a sane range, do metaorder counts look reasonable) before trusting the pipeline on the full dataset.
2. Only after that pilot looks sane: scale up to the full 5-asset, 6–12-month pull the roadmap calls for. That's tens of gigabytes and a genuinely long download — a deliberate, explicit decision to make at that point, not something to trigger automatically from this plan.

Both of those are direct, observed runs rather than blind subagent dispatches — better done in the main session where the output can actually be looked at.
