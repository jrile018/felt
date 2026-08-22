# Metaorder Impact Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and unit-test the reusable core engine — trade-data loading, metaorder clustering, and impact-law fitting — that Phase 2 will point at real Binance history for BTC/ETH/SOL/AVAX/LINK.

**Architecture:** Three small, independently-testable modules under `src/impact/`: `data_loader.py` (parses Binance `aggTrades` CSVs into a standard trade DataFrame), `clustering.py` (groups consecutive same-side trades into metaorders), `impact_model.py` (computes signed relative price impact per metaorder and fits the power-law exponent α in `I(Q) ∝ Q^α`). Each is validated against synthetic data with a known ground truth before Phase 2 ever touches real market data.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy, pytest.

**Spec:** `docs/PROJECT.md`

## Global Constraints

- No paid data, no paid compute — every module must work against free sources (Binance `data.binance.vision` archive) with no API key.
- `data/` is gitignored — raw market data is never committed, only code and small synthetic fixtures used inline in tests.
- All three modules must run without network access — real-data fetching is a separate script (Phase 2), not part of this engine.

---

### Task 1: Project scaffolding + trade-data loader

**Files:**
- Create: `src/impact/__init__.py`
- Create: `src/impact/data_loader.py`
- Create: `tests/conftest.py`
- Test: `tests/test_data_loader.py`

**Interfaces:**
- Produces: `impact.data_loader.load_agg_trades(csv_path: str) -> pandas.DataFrame` with columns `timestamp` (tz-aware `datetime64[ns, UTC]`, sorted ascending), `price` (float), `quantity` (float), `side` (`"buy"` or `"sell"`, the taker's side).

- [ ] **Step 1: Create package init and test path setup**

`src/impact/__init__.py`:
```python
```
(empty file — marks `impact` as a package)

`tests/conftest.py`:
```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
```

- [ ] **Step 2: Write the failing test**

`tests/test_data_loader.py`:
```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_data_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact'` (module doesn't exist yet)

- [ ] **Step 4: Implement the loader**

`src/impact/data_loader.py`:
```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_data_loader.py -v`
Expected: PASS (2 tests)

- [ ] **Step 6: Commit**

```bash
git add src/impact/__init__.py src/impact/data_loader.py tests/conftest.py tests/test_data_loader.py
git commit -m "feat: add Binance aggTrades loader"
```

---

### Task 2: Metaorder clustering

**Files:**
- Create: `src/impact/clustering.py`
- Test: `tests/test_clustering.py`

**Interfaces:**
- Consumes: a trade DataFrame shaped like the output of `impact.data_loader.load_agg_trades` — columns `timestamp`, `price`, `quantity`, `side`.
- Produces: `impact.clustering.cluster_metaorders(trades: pandas.DataFrame, max_gap_seconds: float) -> pandas.DataFrame` with columns `side`, `start`, `end`, `n_trades`, `total_qty`, `vwap`.

- [ ] **Step 1: Write the failing test**

`tests/test_clustering.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_clustering.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact.clustering'`

- [ ] **Step 3: Implement clustering**

`src/impact/clustering.py`:
```python
"""Groups consecutive same-taker-side trades into metaorders.

This is the coarse first-pass heuristic flagged in docs/PROJECT.md's
risk section: it does not attempt to separate multiple traders'
interleaved same-side flow. Phase 5 sensitivity-tests this assumption
against alternative clustering rules before any exponent is reported
as final.
"""

import pandas as pd


def cluster_metaorders(trades: pd.DataFrame, max_gap_seconds: float) -> pd.DataFrame:
    trades = trades.sort_values("timestamp").reset_index(drop=True)

    groups = []
    current = None

    for row in trades.itertuples(index=False):
        if current is None:
            current = _new_group(row)
            continue

        gap = (row.timestamp - current["end"]).total_seconds()
        if row.side == current["side"] and gap <= max_gap_seconds:
            current["end"] = row.timestamp
            current["n_trades"] += 1
            current["total_qty"] += row.quantity
            current["notional"] += row.price * row.quantity
        else:
            groups.append(current)
            current = _new_group(row)

    if current is not None:
        groups.append(current)

    result = pd.DataFrame(groups)
    result["vwap"] = result["notional"] / result["total_qty"]
    return result.drop(columns=["notional"])


def _new_group(row) -> dict:
    return {
        "side": row.side,
        "start": row.timestamp,
        "end": row.timestamp,
        "n_trades": 1,
        "total_qty": row.quantity,
        "notional": row.price * row.quantity,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_clustering.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/impact/clustering.py tests/test_clustering.py
git commit -m "feat: add same-side metaorder clustering"
```

---

### Task 3: Impact features + power-law exponent fitting

**Files:**
- Create: `src/impact/impact_model.py`
- Test: `tests/test_impact_model.py`

**Interfaces:**
- Consumes: a metaorders DataFrame shaped like the output of `impact.clustering.cluster_metaorders` — columns `side`, `vwap`, `total_qty`.
- Produces:
  - `impact.impact_model.add_impact_features(metaorders: pandas.DataFrame, pre_trade_price: float, daily_volume: float) -> pandas.DataFrame` — adds columns `impact` (signed relative price impact) and `q_frac` (size relative to daily volume).
  - `impact.impact_model.fit_power_law(df: pandas.DataFrame, min_q_frac: float = 1e-6) -> dict` — fits `|impact| = c * q_frac^alpha` via log-log OLS, returns `{"alpha": float, "const": float, "r2": float, "n": int}`.

- [ ] **Step 1: Write the failing test**

`tests/test_impact_model.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_impact_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact.impact_model'`

- [ ] **Step 3: Implement impact features and the fitter**

`src/impact/impact_model.py`:
```python
"""Signed relative price impact per metaorder, and power-law exponent
fitting for I(Q) ~ Q^alpha (the square-root law under test)."""

import numpy as np
import pandas as pd


def add_impact_features(
    metaorders: pd.DataFrame, pre_trade_price: float, daily_volume: float
) -> pd.DataFrame:
    df = metaorders.copy()
    sign = np.where(df["side"] == "buy", 1.0, -1.0)
    df["impact"] = sign * (df["vwap"] - pre_trade_price) / pre_trade_price
    df["q_frac"] = df["total_qty"] / daily_volume
    return df


def fit_power_law(df: pd.DataFrame, min_q_frac: float = 1e-6) -> dict:
    """Fit |impact| = const * q_frac^alpha via OLS on logs.

    Rows with q_frac <= min_q_frac or zero impact are dropped — both are
    degenerate in log space, not a source of signal.
    """
    d = df[(df["q_frac"] > min_q_frac) & (df["impact"] != 0)]

    x = np.log(d["q_frac"].to_numpy())
    y = np.log(d["impact"].abs().to_numpy())

    alpha, log_const = np.polyfit(x, y, 1)

    fitted = alpha * x + log_const
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    return {"alpha": alpha, "const": np.exp(log_const), "r2": r2, "n": len(d)}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_impact_model.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Run the full suite**

Run: `pytest tests/ -v`
Expected: PASS (6 tests total across all three modules)

- [ ] **Step 6: Commit**

```bash
git add src/impact/impact_model.py tests/test_impact_model.py
git commit -m "feat: add impact features and power-law exponent fitting"
```

---

## What Phase 2 picks up

With this engine in place and tested against synthetic ground truth, Phase 2 writes a `scripts/fetch_binance_trades.py` that pulls real `aggTrades` history from `data.binance.vision` for the five target assets, then runs the same `load_agg_trades → cluster_metaorders → add_impact_features → fit_power_law` pipeline against it — per asset, with bootstrap confidence intervals on α instead of a single point estimate. That's a separate plan, written once we can see what the real data actually looks like.
