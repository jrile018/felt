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
