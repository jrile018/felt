# Phase 4 No-Arbitrage Constraint and Kyle's Lambda Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether the fitted impact exponent and decay kernel shape are consistent with Gatheral (2010)'s no-dynamic-arbitrage constraint, and reconcile a directly-estimated Kyle's λ against the local sensitivity implied by the √Q law.

**Important scope note, established by research before this plan was written (not guessed):** Gatheral's theorem states, precisely, that *exponential* decay of market impact is compatible with no-dynamic-arbitrage **only** for *linear* impact (α = 1) — any strictly concave impact (α < 1, e.g. the √Q law) combined with an exponential kernel admits a dynamic arbitrage. For *power-law* impact combined with a *power-law* decay kernel `G(t) ~ t^-γ`, the literature (Gatheral 2010; operationalized empirically by Schneider & Lillo 2018) gives a **necessary** condition — `α + γ ≥ 1` — not a sufficient one; proving arbitrage-freedom outright requires an explicit round-trip cost-minimization that remains, per Schneider & Lillo's own empirical work, incompletely characterized even in the academic literature. This plan implements the necessary-condition test honestly labeled as such — it does not claim to prove absence of arbitrage, only to check the one condition that's cleanly implementable and citable.

**Architecture:** Three independent tasks. Task 1 adds a power-law decay kernel fit to `src/impact/decay.py` (alongside Phase 3's exponential fit) and compares the two via **AICc** — the small-sample-corrected AIC, not plain AIC (verified numerically before this plan was written: decay curves have very few horizon points relative to 3–4 fitted parameters, a regime where plain AIC under-penalizes the power-law model's extra parameter and picks it even on exponential-generated data — AICc fixes this reliably across seeds). Task 2 adds a new module, `src/impact/arbitrage.py`, implementing the necessary-condition check described above. Task 3 extends `src/impact/analysis.py` with a Kyle's-λ-vs-√Q-law reconciliation function, built on `compare_impact_models`'s existing linear-model fit (Kyle's λ *is* that linear model's slope — no new fitting needed, just interpretation).

**Tech Stack:** Python 3.11+, pandas, numpy, scipy (`curve_fit`), pytest.

**Spec:** `docs/PROJECT.md`

## Global Constraints

- No paid data, no paid compute. This is pure library code — no file I/O, no network calls.
- Every public function validates its inputs and raises `ValueError` naming the bad value/condition, per the established Phase 1–3 pattern.
- `arbitrage.py`'s necessary-condition check must not overclaim: its docstrings and return values must make clear it tests a *necessary*, not sufficient, condition (see the scope note above). Do not add language suggesting it proves or disproves arbitrage-freedom outright.

---

### Task 1: Power-law decay kernel and AICc comparison

**Files:**
- Modify: `src/impact/decay.py`
- Test: `tests/test_decay.py` (add tests)

**Interfaces:**
- Produces: `impact.decay.fit_power_law_kernel(decay_curve: pandas.DataFrame) -> dict` — `{"perm": float, "peak": float, "t0": float, "gamma": float, "r2": float}`. Mirrors `fit_decay_kernel`'s exponential fit but for `I(t) = perm + (peak - perm) * (1 + t/t0)^(-gamma)`.
- Produces: `impact.decay.compare_decay_kernels(decay_curve: pandas.DataFrame) -> dict` — `{"exponential": {"aicc": float, "params": dict | None, "error": str | None}, "power_law": {...}}`. A model that fails to fit gets `aicc=inf`, `params=None`, and its error message — the comparison always returns both keys rather than raising.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_decay.py`:
```python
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
```
(`np` is already imported at the top of `tests/test_decay.py` from Task 2 of Phase 3 — don't re-import it.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_decay.py -v`
Expected: the 4 new tests FAIL with `ImportError: cannot import name 'fit_power_law_kernel' from 'impact.decay'`. The 10 existing tests still PASS.

- [ ] **Step 3: Implement the power-law kernel fit and AICc comparison**

Append to the end of `src/impact/decay.py`:
```python
def _decay_model_power_law(t, perm, peak, t0, gamma):
    return perm + (peak - perm) * (1.0 + t / t0) ** (-gamma)


def fit_power_law_kernel(decay_curve: pd.DataFrame) -> dict:
    """Fit I(t) = perm + (peak - perm) * (1 + t/t0)^(-gamma) to an
    empirical decay curve via nonlinear least squares. Mirrors
    fit_decay_kernel's exponential fit but for a power-law decay shape
    -- the functional form the propagator-model literature (Bouchaud,
    Gefen, Potters, Wyart) generally favors over pure exponential decay.

    Returns {"perm": float, "peak": float, "t0": float, "gamma": float,
    "r2": float}. gamma is the power-law decay exponent -- the quantity
    Gatheral's (2010) necessary no-arbitrage condition (alpha + gamma >= 1,
    checked in impact.arbitrage.check_no_arbitrage_condition) is stated
    in terms of.
    """
    if len(decay_curve) < 5:
        raise ValueError(
            f"fit_power_law_kernel needs at least 5 horizon points to fit "
            f"4 parameters with a spare degree of freedom, got {len(decay_curve)}"
        )
    missing = {"horizon_seconds", "mean_impact"} - set(decay_curve.columns)
    if missing:
        raise ValueError(f"decay_curve is missing required column(s): {sorted(missing)}")

    t = decay_curve["horizon_seconds"].to_numpy(dtype=float)
    y = decay_curve["mean_impact"].to_numpy(dtype=float)

    peak0 = y[np.argmin(t)]
    perm0 = y[np.argmax(t)]
    positive_t = t[t > 0]
    t0_0 = max(float(positive_t.min()), 1.0) if len(positive_t) else 1.0

    try:
        params, _ = curve_fit(
            _decay_model_power_law,
            t,
            y,
            p0=[perm0, peak0, t0_0, 0.5],
            maxfev=20000,
            bounds=([-np.inf, -np.inf, 1e-6, 1e-3], [np.inf, np.inf, np.inf, 10.0]),
        )
    except RuntimeError as exc:
        raise ValueError(f"power-law decay kernel fit did not converge: {exc}") from exc

    perm, peak, t0, gamma = params
    fitted = _decay_model_power_law(t, *params)
    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"perm": perm, "peak": peak, "t0": t0, "gamma": gamma, "r2": r2}


def _aicc(residuals: np.ndarray, n_params: int) -> float:
    """Small-sample-corrected AIC: AICc = AIC + 2k(k+1)/(n-k-1).

    Decay curves typically have very few horizon points relative to the
    3-4 fitted parameters here -- plain AIC under-penalizes the extra
    parameter in the power-law model in that regime (verified before
    this plan was written: it picked the power-law model even on
    exponential-generated data at n=10). AICc corrects for this.
    """
    n = len(residuals)
    rss = np.sum(residuals**2)
    aic = n * np.log(rss / n) + 2 * n_params
    return aic + (2 * n_params * (n_params + 1)) / (n - n_params - 1)


def compare_decay_kernels(decay_curve: pd.DataFrame) -> dict:
    """Fit both an exponential and a power-law decay kernel to the same
    empirical decay curve, and compare them via AICc. Lower AICc is the
    better-supported kernel shape.

    Returns {"exponential": {"aicc": float, "params": dict | None,
    "error": str | None}, "power_law": {...}}. A model that fails to
    converge or lacks enough points gets aicc=inf and params=None rather
    than raising, so the comparison always returns both keys.
    """
    t = decay_curve["horizon_seconds"].to_numpy(dtype=float)
    y = decay_curve["mean_impact"].to_numpy(dtype=float)

    results = {}

    try:
        exp_fit = fit_decay_kernel(decay_curve)
        fitted = _decay_model(t, exp_fit["perm"], exp_fit["peak"], exp_fit["tau"])
        results["exponential"] = {
            "aicc": _aicc(y - fitted, n_params=3),
            "params": exp_fit,
            "error": None,
        }
    except ValueError as exc:
        results["exponential"] = {"aicc": float("inf"), "params": None, "error": str(exc)}

    try:
        pow_fit = fit_power_law_kernel(decay_curve)
        fitted = _decay_model_power_law(
            t, pow_fit["perm"], pow_fit["peak"], pow_fit["t0"], pow_fit["gamma"]
        )
        results["power_law"] = {
            "aicc": _aicc(y - fitted, n_params=4),
            "params": pow_fit,
            "error": None,
        }
    except ValueError as exc:
        results["power_law"] = {"aicc": float("inf"), "params": None, "error": str(exc)}

    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_decay.py -v`
Expected: PASS (14 tests)

- [ ] **Step 5: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: PASS (33 tests total: 29 from Phases 1-3 plus 4 from this task)

- [ ] **Step 6: Commit**

```bash
git add src/impact/decay.py tests/test_decay.py
git commit -m "feat: add power-law decay kernel and AICc kernel comparison"
```

---

### Task 2: Gatheral no-arbitrage necessary-condition check

**Files:**
- Create: `src/impact/arbitrage.py`
- Test: `tests/test_arbitrage.py`

**Interfaces:**
- Produces: `impact.arbitrage.check_no_arbitrage_condition(alpha: float, kernel_type: str, kernel_params: dict, linear_tolerance: float = 0.05) -> dict`. `kernel_type` is `"exponential"` or `"power_law"`. For `"power_law"`, `kernel_params` must contain `"gamma"`. Returns a dict whose exact keys depend on `kernel_type` (see below) but always includes `"kernel_type"`, `"consistent"` (bool), and `"condition"` (a human-readable citation of which theorem/inequality was checked).

- [ ] **Step 1: Write the failing tests**

`tests/test_arbitrage.py`:
```python
import pytest

from impact.arbitrage import check_no_arbitrage_condition


def test_linear_impact_with_exponential_kernel_is_consistent():
    result = check_no_arbitrage_condition(alpha=1.0, kernel_type="exponential", kernel_params={})

    assert result["consistent"] is True
    assert result["kernel_type"] == "exponential"
    assert result["distance_from_linear"] == pytest.approx(0.0)


def test_concave_impact_with_exponential_kernel_is_inconsistent():
    result = check_no_arbitrage_condition(alpha=0.5, kernel_type="exponential", kernel_params={})

    assert result["consistent"] is False
    assert result["distance_from_linear"] == pytest.approx(0.5)


def test_power_law_kernel_satisfying_necessary_condition_is_consistent():
    result = check_no_arbitrage_condition(
        alpha=0.5, kernel_type="power_law", kernel_params={"gamma": 0.6}
    )

    assert result["consistent"] is True
    assert result["margin"] == pytest.approx(0.1)
    assert result["necessary_only"] is True


def test_power_law_kernel_violating_necessary_condition_is_inconsistent():
    result = check_no_arbitrage_condition(
        alpha=0.5, kernel_type="power_law", kernel_params={"gamma": 0.3}
    )

    assert result["consistent"] is False
    assert result["margin"] == pytest.approx(-0.2)


def test_unknown_kernel_type_raises_clear_error():
    with pytest.raises(ValueError, match="kernel_type"):
        check_no_arbitrage_condition(alpha=0.5, kernel_type="gaussian", kernel_params={})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_arbitrage.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'impact.arbitrage'`

- [ ] **Step 3: Implement the check**

`src/impact/arbitrage.py`:
```python
"""Gatheral (2010)'s no-dynamic-arbitrage constraint, checked against
already-fitted impact and decay-kernel parameters.

Scope, precisely: Gatheral proved that EXPONENTIAL decay of market
impact is compatible with no-dynamic-arbitrage ONLY for LINEAR impact
(alpha = 1) -- any strictly concave impact (alpha < 1, e.g. the sqrt
law) combined with an exponential kernel admits a dynamic arbitrage.
For POWER-LAW impact combined with a POWER-LAW decay kernel G(t) ~
t^-gamma, the literature gives a NECESSARY condition -- alpha + gamma
>= 1 -- not a sufficient one (Schneider & Lillo 2018 operationalized
this empirically and found satisfying it does not by itself prove
arbitrage-freedom; a definitive answer needs an explicit round-trip
cost-minimization this module does not attempt).

This module checks exactly those two conditions and labels each result
with whether it's a full theorem outcome or a necessary-only test --
it never claims to prove or disprove arbitrage-freedom outright.
"""


def check_no_arbitrage_condition(
    alpha: float, kernel_type: str, kernel_params: dict, linear_tolerance: float = 0.05
) -> dict:
    """Check the fitted (alpha, kernel) combination against Gatheral's
    no-dynamic-arbitrage constraint.

    alpha: the fitted power-law impact exponent (impact_model.fit_power_law's
        "alpha"). alpha = 1 is linear impact (Kyle's model); alpha < 1 is
        concave (the sqrt law regime).
    kernel_type: "exponential" or "power_law".
    kernel_params: for "power_law", must contain "gamma" (the fitted
        decay exponent from decay.fit_power_law_kernel's "gamma"). Unused
        for "exponential".
    linear_tolerance: how close alpha must be to 1.0 to call an
        exponential kernel "consistent" -- real fits never land on
        exactly 1.0, so this is a pragmatic knob, not part of the
        theorem itself. The raw distance is always reported alongside
        the boolean so the caller can apply their own judgment.
    """
    if kernel_type == "exponential":
        distance_from_linear = abs(alpha - 1.0)
        return {
            "kernel_type": "exponential",
            "consistent": distance_from_linear <= linear_tolerance,
            "condition": (
                "Gatheral (2010): exponential decay is compatible with "
                "no-dynamic-arbitrage only for linear impact (alpha = 1); "
                "any alpha != 1 combined with an exponential kernel admits "
                "a dynamic arbitrage."
            ),
            "alpha": alpha,
            "distance_from_linear": distance_from_linear,
            "necessary_only": False,
        }

    if kernel_type == "power_law":
        if "gamma" not in kernel_params:
            raise ValueError(
                f"kernel_params must contain 'gamma' for kernel_type='power_law', "
                f"got {sorted(kernel_params.keys())}"
            )
        gamma = kernel_params["gamma"]
        margin = alpha + gamma - 1.0
        return {
            "kernel_type": "power_law",
            "consistent": margin >= 0,
            "condition": (
                "Gatheral (2010): necessary condition for power-law impact "
                "+ power-law decay is alpha + gamma >= 1."
            ),
            "alpha": alpha,
            "gamma": gamma,
            "margin": margin,
            "necessary_only": True,
            "note": (
                "This is a NECESSARY, not sufficient, condition (Schneider "
                "& Lillo 2018) -- satisfying it does not prove absence of "
                "arbitrage, only that this specific necessary test doesn't "
                "rule it out."
            ),
        }

    raise ValueError(
        f"kernel_type must be 'exponential' or 'power_law', got {kernel_type!r}"
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_arbitrage.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/impact/arbitrage.py tests/test_arbitrage.py
git commit -m "feat: add Gatheral no-arbitrage necessary-condition check"
```

---

### Task 3: Kyle's lambda reconciliation

**Files:**
- Modify: `src/impact/analysis.py`
- Test: `tests/test_analysis.py` (add tests)

**Interfaces:**
- Produces: `impact.analysis.reconcile_kyle_lambda(power_law_params: dict, linear_params: dict, q_frac_reference: float) -> dict` — `{"kyle_lambda": float, "sqrt_law_implied_lambda": float, "ratio": float, "q_frac_reference": float}`.
- Consumes: `power_law_params` shaped like `compare_impact_models(...)["power_law"]["params"]` (keys `"const"`, `"alpha"`); `linear_params` shaped like `compare_impact_models(...)["linear"]["params"]` (keys `"slope"`, `"intercept"`) — Kyle's lambda IS that linear model's slope, no new fitting needed.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_analysis.py`:
```python
from impact.analysis import reconcile_kyle_lambda


def test_reconcile_kyle_lambda_ratio_is_one_when_they_agree():
    alpha, c, q_ref = 0.5, 0.02, 0.01
    implied_lambda = alpha * c * q_ref ** (alpha - 1.0)  # = 0.1

    result = reconcile_kyle_lambda(
        power_law_params={"const": c, "alpha": alpha},
        linear_params={"slope": implied_lambda, "intercept": 0.0},
        q_frac_reference=q_ref,
    )

    assert result["sqrt_law_implied_lambda"] == pytest.approx(0.1)
    assert result["kyle_lambda"] == pytest.approx(0.1)
    assert result["ratio"] == pytest.approx(1.0)


def test_reconcile_kyle_lambda_ratio_reflects_disagreement():
    alpha, c, q_ref = 0.5, 0.02, 0.01

    result = reconcile_kyle_lambda(
        power_law_params={"const": c, "alpha": alpha},
        linear_params={"slope": 0.05, "intercept": 0.0},
        q_frac_reference=q_ref,
    )

    assert result["ratio"] == pytest.approx(0.5)


def test_reconcile_kyle_lambda_rejects_nonpositive_q_frac_reference():
    with pytest.raises(ValueError, match="q_frac_reference"):
        reconcile_kyle_lambda(
            power_law_params={"const": 0.02, "alpha": 0.5},
            linear_params={"slope": 0.1, "intercept": 0.0},
            q_frac_reference=0.0,
        )
```
(`pytest` is already imported at the top of `tests/test_analysis.py` — don't re-import it.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_analysis.py -v`
Expected: the 3 new tests FAIL with `ImportError: cannot import name 'reconcile_kyle_lambda' from 'impact.analysis'`. The existing tests still PASS.

- [ ] **Step 3: Implement the reconciliation function**

Append to the end of `src/impact/analysis.py`:
```python
def reconcile_kyle_lambda(
    power_law_params: dict, linear_params: dict, q_frac_reference: float
) -> dict:
    """Compare the directly-estimated Kyle's lambda (the linear model's
    slope from compare_impact_models) against the local impact
    sensitivity implied by the fitted square-root law at a reference
    order size.

    I(Q) = c * Q^alpha implies dI/dQ = alpha * c * Q^(alpha - 1) -- the
    "local" impact sensitivity a linear (Kyle-style) model would need to
    match at that specific order size. This function computes that
    implied sensitivity and compares it to the separately-estimated
    linear-model slope; a ratio far from 1 means Kyle's lambda and the
    sqrt law disagree on the magnitude of impact, as several empirical
    equity studies have found.

    power_law_params: {"const": c, "alpha": alpha} -- e.g.
        compare_impact_models(df)["power_law"]["params"].
    linear_params: {"slope": ..., "intercept": ...} -- e.g.
        compare_impact_models(df)["linear"]["params"]; "slope" is taken
        as the directly-estimated Kyle's lambda.
    q_frac_reference: the order size (as a fraction of daily volume) at
        which to evaluate the sqrt law's local sensitivity -- e.g. the
        median q_frac in the dataset the models were fit on.
    """
    if q_frac_reference <= 0:
        raise ValueError(
            f"q_frac_reference must be positive, got {q_frac_reference}"
        )

    c = power_law_params["const"]
    alpha = power_law_params["alpha"]
    kyle_lambda = linear_params["slope"]

    sqrt_law_implied_lambda = alpha * c * q_frac_reference ** (alpha - 1.0)
    ratio = (
        kyle_lambda / sqrt_law_implied_lambda
        if sqrt_law_implied_lambda != 0
        else float("nan")
    )

    return {
        "kyle_lambda": kyle_lambda,
        "sqrt_law_implied_lambda": sqrt_law_implied_lambda,
        "ratio": ratio,
        "q_frac_reference": q_frac_reference,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_analysis.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: PASS (all tests from earlier tasks plus 5 from Task 2 plus 3 from this task — run the suite and confirm the actual total, this is a sanity check, not a hard requirement)

- [ ] **Step 6: Commit**

```bash
git add src/impact/analysis.py tests/test_analysis.py
git commit -m "feat: add Kyle's lambda reconciliation against the sqrt law"
```

---

## What happens after this plan

This closes out the theory-testing machinery the roadmap calls for in Phases 1–4. What's still missing is real data: every number these four phases' functions have produced so far comes from synthetic ground truth. The actual research result — what alpha, tau/gamma, and the Gatheral/Kyle checks look like on real BTCUSDT (and eventually the other 4 assets) — requires the pilot run flagged as a manual follow-up back in Phase 2's plan and never yet executed. That pilot, followed by Phase 5's sensitivity analysis over the metaorder-clustering assumptions, is what turns this tested engine into the actual paper.
