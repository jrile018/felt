# Market Impact Universality in Crypto — Project Spec

**Full background & literature comparison:** see the [Universality Tests research brief](https://claude.ai/code/artifact/9d3ab0f1-55f6-4f64-9dd1-94fb28d68688) — this file is the condensed, working spec that the implementation plans build against.

## Research question

The square-root law of price impact — impact of a metaorder scales as `I(Q) ∝ Q^0.5`, where `Q` is order size relative to daily volume — is one of the most robustly confirmed regularities in market microstructure, recently reconfirmed to high precision on equities (Tokyo Stock Exchange, 8-year full-account study, 2024–25; Nasdaq, 2025). It has never been rigorously tested on cryptocurrency limit order book data, despite crypto being structurally *better* suited to the test than equities: the full order book and every trade are public, so metaorders can be reconstructed from public data instead of requiring proprietary broker records.

Sitting underneath the square-root law is a sharper, falsifiable claim: Gatheral (2010) proved that if impact is *transient* (decaying after the trade, per the propagator models of Bouchaud/Gefen/Potters/Wyart), then no-dynamic-arbitrage forces a strict mathematical relationship between the shape of `I(Q)` and the decay rate of the impact kernel `K(t)`. This constraint has never been tested where true order flow is public.

**This project asks two linked questions:**

1. Does `I(Q) ∝ Q^0.5` hold across major crypto spot markets, and is the exponent stable across assets and volatility regimes?
2. Does the empirically estimated decay kernel `K(t)` satisfy Gatheral's no-arbitrage admissibility constraint — and separately, does Kyle's λ (estimated from order-flow imbalance) reconcile with the impact magnitude implied by the √Q law?

Either outcome — confirmation or violation — is a citable result. No published study has run this test on crypto LOB data.

## Data

- **Source:** Binance public data archive (`data.binance.vision`) — free, no auth, no rate limit, daily/monthly `aggTrades` dumps back to 2017, tick-level with taker side (`is_buyer_maker` flag).
- **Assets:** BTC/USDT, ETH/USDT, SOL/USDT, AVAX/USDT, LINK/USDT spot, 6–12 months each.
- **Secondary/validation:** Kraken official OHLCVT CSV exports; Tardis.dev free L2 samples for order-book-depth cross-checks.

## Roadmap

| Phase | Weeks | Deliverable |
|---|---|---|
| 1 | 1–2 | Core engine: trade-data loader, metaorder clustering, impact-law fitting — validated on synthetic data. *(this plan)* |
| 2 | 3–4 | Run the engine on real historical data for all 5 assets; estimate α per asset with bootstrap CIs; compare to linear/log alternatives via AIC. |
| 3 | 5–6 | Decompose permanent vs. transient impact from post-trade price paths; estimate decay kernel `K(t)`. |
| 4 | 7–8 | Test Gatheral's no-arbitrage constraint against the fitted kernel; estimate Kyle's λ from order-flow imbalance and test reconciliation with `λ(Q) ∝ Q^-0.5`. |
| 5 | 9–10 | Sensitivity analysis on clustering assumptions; write-up; arXiv preprint. |

## Success criteria

- A fitted exponent α per asset, with a bootstrap confidence interval, reported against the α = 0.5 null.
- An estimated kernel `K(t)` tested against Gatheral's admissibility bound — pass/fail, not a vibe.
- A documented sensitivity table over metaorder-clustering assumptions (this is the main source of estimation ambiguity flagged in the research brief).
- A written report suitable for an arXiv preprint, regardless of which way the result goes.

## Phase 2 must-haves (from Phase 1's final review)

Carried forward here because the Phase 1 SDD workspace gets deleted once merged — these are concrete guards Phase 2's real-data script needs that the engine itself intentionally left to the caller:

- Before calling `fit_power_law`, check at least 2 rows survive the `q_frac`/`impact` filters; raise a clear error ("insufficient non-degenerate metaorders for impact fit") instead of letting `np.polyfit` throw a bare `TypeError` on an empty array.
- Validate `pre_trade_price > 0` and `daily_volume > 0` before calling `add_impact_features` — a zero or negative price divides-by-zero into `impact`.
- Validate the DataFrame passed to `cluster_metaorders`/`add_impact_features` actually has the expected columns before calling — real Binance data will fail these assumptions in ways synthetic test data never did.
- `data_loader.py`'s `is_buyer_maker` cast relies on pandas' implicit True/False string inference; prefer an explicit `raw["is_buyer_maker"] == "True"` comparison once real archive files are in the loop, for clarity if not correctness.

## Known risks (from the research brief)

- Metaorder reconstruction from public trades is a clustering judgment call, not a measurement — different clustering rules can shift α. Mitigation: sensitivity table across clustering parameters (Phase 5), not a single reported number.
- Permanent-impact estimation (Phase 3) needs a long enough post-trade window to see transience decay without unrelated news contaminating the path. Budget real time for this; don't treat the first kernel estimate as final.

## Pilot run (real data, single day)

First live run of the full Phase 1–4 pipeline, ahead of the Phase 2 scale-up:
BTCUSDT, `2026-08-20`, `data.binance.vision` aggTrades archive (1,612,809
trades). Driven by `scripts/run_pilot.py` — not part of the tested engine,
a one-off manual check. Two real bugs surfaced and were fixed before these
numbers are meaningful (see git log for full detail):

1. **Microsecond-precision `transact_time`.** Binance migrated some
   aggTrades archives from millisecond- to microsecond-epoch timestamps in
   2025; `data_loader.py` hardcoded `unit="ms"`, landing every timestamp
   ~55,000 years in the future and corrupting gap-based clustering. Fixed
   with per-file unit auto-detection by magnitude.
2. **Global vs. local reference price.** `add_impact_features` and
   `compute_impact_decay_curve` measured impact against a single
   session-wide anchor price (the day's first trade) for every metaorder.
   Over a full day, BTC's own price drift dwarfs any individual
   metaorder's impact, so this swamped the size-vs-impact signal (α came
   out near zero, r² ≈ 0.004). Fixed by computing each metaorder's own
   local arrival price (last trade strictly before it starts).

**Clustering:** `max_gap_seconds=1.0` → 196,503 metaorders from 1.6M
trades (mean 8.2 trades/metaorder, median 2, max 488).

**Impact law fit** (n=64,718 after filtering): the two fitting approaches
disagree —
- OLS on logs (`fit_power_law`): α = 0.907, 95% bootstrap CI [0.890, 0.927], r² = 0.115.
- Direct nonlinear fit to the raw response (`compare_impact_models`, used
  for AIC): α = 0.530 — much closer to the textbook √Q value, but not the
  same estimator.

r² = 0.115 is weak: order size explains little of the variance in a
single day's impact at the individual-metaorder level, and the α point
estimate is not robust to which of the two fitting methods is used. Not
a basis for a confirmed exponent on its own.

**Kyle's λ reconciliation:** λ_Kyle = 0.297 vs. √-law-implied λ = 6.61
(ratio 0.045) at the median trade size — the two models diverge sharply
away from where a linear model is calibrated, as expected for a concave
impact law.

**Decay curve:** unexpected — mean impact *rises* monotonically from
t=0 (1.5bps) to t=4h (9.3bps) rather than decaying from a peak toward a
lower permanent level. The fitted exponential kernel's τ ≈ 490,000s
(~5.7 days) says no decay was detectable within the 4-hour window
studied. Plausible explanations: genuine short-horizon momentum in
crypto order flow, a single trending day, or (most likely, per the
Known Risks below) the same-side-consecutive-trade clustering heuristic
picking up crowd/momentum flow rather than single-institution
metaorders. Needs the Phase 5 clustering sensitivity table before
drawing any conclusion.

**No-arbitrage check:** both kernel specifications fail Gatheral's
condition at these fitted parameters — exponential kernel: `|α − 1| =
0.093 > 0.05` tolerance; power-law kernel: necessary condition `α + γ −
1 = −0.092 < 0`. Given the weak impact-law fit and the non-decaying
kernel above, this is a data-quality-limited result, not yet a claim
about the true kernel shape.

**Takeaway:** the engine runs correctly end-to-end on real data and the
Gatheral/Kyle machinery produces well-formed output, but a single day of
one asset is not enough signal for a reportable exponent or arbitrage
verdict — consistent with the roadmap already calling for multi-asset,
multi-month data (Phase 2) and a clustering sensitivity table (Phase 5)
before any number here is treated as final.

## Tech stack

Python, pandas, numpy, scipy (curve fitting, bootstrap), pytest. No paid data, no paid compute.
