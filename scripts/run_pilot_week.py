"""Scaled-up pilot: fetch a full week of real BTCUSDT trades and run the
full Phase 1-4 pipeline against the pooled tape.

Not part of the tested engine (no unit tests here on purpose) -- this
extends the single-day pilot (scripts/run_pilot.py) once that pilot
surfaced and fixed two real bugs (microsecond timestamps, global vs.
local reference price). A single day gave weak signal (r^2=0.115); this
pools a full week to see whether the exponent stabilizes.

Metaorder clustering and arrival-price lookup both run on the full
pooled, chronologically-sorted multi-day trade tape, so a metaorder that
happens to straddle midnight is still clustered correctly and still gets
a genuine last-trade-before-it arrival price -- no library changes were
needed for that. Size normalization (q_frac) uses the AVERAGE daily
volume across the whole week (total volume / number of days), matching
the standard convention in the impact literature (Toth et al. 2011) of
normalizing by an estimation-period average rather than each metaorder's
own day's realized volume, which is itself noisy.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from impact.analysis import bootstrap_alpha, compare_impact_models, reconcile_kyle_lambda
from impact.arbitrage import check_no_arbitrage_condition
from impact.clustering import cluster_metaorders
from impact.data_loader import load_agg_trades
from impact.decay import attach_post_trade_prices, compare_decay_kernels, compute_impact_decay_curve
from impact.fetch import download_daily_trades
from impact.impact_model import add_impact_features, attach_arrival_prices, fit_power_law

SYMBOL = "BTCUSDT"
DATES = [
    "2026-08-15",
    "2026-08-16",
    "2026-08-17",
    "2026-08-18",
    "2026-08-19",
    "2026-08-20",
    "2026-08-21",
]
MAX_GAP_SECONDS = 1.0
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / SYMBOL


def main():
    all_trades = []
    for date in DATES:
        print(f"Fetching {SYMBOL} {date}...")
        csv_path = download_daily_trades(SYMBOL, date, DATA_DIR)
        day_trades = load_agg_trades(str(csv_path))
        print(f"  {len(day_trades):,} trades")
        all_trades.append(day_trades)

    trades = pd.concat(all_trades, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    print(
        f"\nPooled {len(trades):,} trades across {len(DATES)} days, "
        f"{trades['timestamp'].min()} to {trades['timestamp'].max()}"
    )

    metaorders = cluster_metaorders(trades, max_gap_seconds=MAX_GAP_SECONDS)
    print(f"Clustered into {len(metaorders):,} metaorders (max_gap_seconds={MAX_GAP_SECONDS})")
    print(metaorders["n_trades"].describe())

    daily_volume = float(trades["quantity"].sum()) / len(DATES)
    print(f"\naverage daily_volume over the week={daily_volume:.4f} BTC")

    metaorders = attach_arrival_prices(metaorders, trades)
    n_missing_arrival = int(metaorders["arrival_price"].isna().sum())
    print(f"metaorders with no arrival price available (dropped downstream): {n_missing_arrival}")

    featured = add_impact_features(metaorders, daily_volume=daily_volume)

    fit = fit_power_law(featured)
    print("\n=== Impact law fit: I(Q) = const * Q^alpha ===")
    print(f"alpha={fit['alpha']:.4f}  const={fit['const']:.6g}  r2={fit['r2']:.4f}  n={fit['n']}")

    boot = bootstrap_alpha(featured, n_boot=500, seed=0)
    print(
        f"bootstrap: alpha={boot['alpha']:.4f}  "
        f"95% CI=[{boot['ci_low']:.4f}, {boot['ci_high']:.4f}]  "
        f"n_boot_used={boot['n_boot_used']}"
    )

    models = compare_impact_models(featured)
    print("\n=== Functional-form comparison (AIC, lower is better) ===")
    for name, res in models.items():
        print(f"  {name}: aic={res['aic']:.2f}  params={res['params']}")

    q_frac_reference = float(featured["q_frac"].median())
    kyle = reconcile_kyle_lambda(models["power_law"]["params"], models["linear"]["params"], q_frac_reference)
    print("\n=== Kyle's lambda reconciliation ===")
    print(
        f"kyle_lambda={kyle['kyle_lambda']:.6g}  "
        f"sqrt_law_implied_lambda={kyle['sqrt_law_implied_lambda']:.6g}  "
        f"ratio={kyle['ratio']:.4f}  (at q_frac_reference={q_frac_reference:.6g})"
    )

    horizons = [0, 30, 60, 120, 300, 600, 1800, 3600, 7200, 14400]
    with_prices = attach_post_trade_prices(metaorders, trades[["timestamp", "price"]], horizons)
    curve = compute_impact_decay_curve(with_prices, horizons_seconds=horizons)
    print("\n=== Impact decay curve ===")
    print(curve.to_string(index=False))

    kernels = compare_decay_kernels(curve)
    print("\n=== Kernel comparison (AICc, lower is better) ===")
    for name, res in kernels.items():
        print(f"  {name}: aicc={res['aicc']:.2f}  params={res['params']}  error={res['error']}")

    finite_kernels = {k: v for k, v in kernels.items() if v["aicc"] < float("inf")}
    best_kernel = min(finite_kernels, key=lambda k: finite_kernels[k]["aicc"]) if finite_kernels else None
    print(f"\nBest-fit kernel: {best_kernel}")

    print("\n=== No-dynamic-arbitrage check (Gatheral 2010) ===")
    exp_check = check_no_arbitrage_condition(fit["alpha"], "exponential", {})
    print(f"exponential kernel: {exp_check}")
    if kernels["power_law"]["params"] is not None:
        gamma = kernels["power_law"]["params"]["gamma"]
        pow_check = check_no_arbitrage_condition(fit["alpha"], "power_law", {"gamma": gamma})
        print(f"power-law kernel:   {pow_check}")


if __name__ == "__main__":
    main()
