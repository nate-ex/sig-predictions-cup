"""D-delta v1: national-swing sensitivity of one contract (Nate 15:35 "yes to all").

Probit margin model (reports/plan-new-strategies-2026-10-01.md, Part 1b(d)):

- A race's win probability is ``P = Phi(m / s)`` with ``m`` the expected margin (pts) and
  ``s`` the office's uncertainty scale (6 Senate/Governor, 7 House, 4 chamber control).
- A national swing of ``n`` sigma (sigma = 3.4 margin pts) against a position moves the
  margin by ``n * sigma`` the wrong way, so the side-relative fair value ``v`` of the
  held side falls to ``Phi(Phi^-1(v) - n * sigma / s)``.
- Per-share loss: ``L_n(v) = v - Phi(Phi^-1(v) - n * sigma / s)`` with ``v`` clamped to
  ``[clamp, 1 - clamp]`` (model-risk safety: a 0.999 contract is charged like 0.98).
- Charge of a leg (``q`` shares of one side, cost basis ``c``):
  ``max(min(q * L_n(v), c), floor * c)`` (floor = 5% of cost). The ``min(., c)`` cap
  (``RiskLimits.d_swing_cap_at_cost``, Nate 2026-10-01 "size by worst-case loss") limits
  a leg's charge to the money it can actually lose: a long contract can never lose more
  than its cost basis. Without the cap a deep, cheap leg (e.g. 87,260 NO at 0.015 =
  cost 1,309 on a race whose NO is fair at ~0.98) was charged ~21,000 in the 2.5-sigma
  measure, ~16x its maximum possible loss. ROLLBACK: ``d_swing_cap_at_cost=False``
  restores ``max(q * L_n(v), floor * c)``.
- Monotonicity (relied on by risk/exposure.py's scenario endpoints): ``q * L_n(v)``,
  ``c`` and ``floor * c`` are each non-decreasing in ``|q|`` and ``c``; ``min`` and
  ``max`` of non-decreasing functions are non-decreasing, so the capped charge is still
  non-decreasing in both.

Hedge credit (``RiskLimits.d_swing_hedge_credit``). The account measure sums signed
legs, so a leg pointing the other way OFFSETS the scenario. ``"loss"`` (default, the
original rule) credits such a hedge with ``leg_charge`` = its loss in the OPPOSITE swing.
That is only right for a symmetric (linear) leg: in the swing that hurts the account a
near-decided hedge can gain at most ``1 - v`` per share (NO fair at 0.985 gains <= 0.015
in a 2.5-sigma swing toward it, but is credited ~0.24 with the 0.98 clamp). ``"gain"``
credits ``min(q * G_n(v), leg_charge)`` with ``G_n(v) = Phi(Phi^-1(v) + n * sigma / s)
- v`` (unclamped ``v``), never more than ``"loss"``; no usable fair value -> no credit.
This is why a recycler sell of 16,052 NO @0.995 (exchange 1077) raised the tail by
~3.3k under ``"loss"``: it removed an over-credited hedge.

"Adverse direction" is always the direction in which the HELD side loses: a pro-D leg
(YES on a D market / NO on an R market) loses on a swing toward R, a pro-R leg on a swing
toward D. In both cases ``v`` is the held side's own fair value, so one formula serves.
"""

from __future__ import annotations

import math
from functools import lru_cache
from statistics import NormalDist

from sigcup.core.config import RiskLimits
from sigcup.core.models import Office

_N = NormalDist()


def office_scale(office: Office | None, limits: RiskLimits) -> float:
    """Probit scale ``s`` for an office. Unknown office -> the most sensitive scale."""
    if office is Office.SENATE:
        return limits.d_swing_scale_senate
    if office is Office.GOVERNOR:
        return limits.d_swing_scale_governor
    if office is Office.HOUSE:
        return limits.d_swing_scale_house
    if office is Office.CHAMBER:
        return limits.d_swing_scale_chamber
    return limits.d_swing_scale_unknown


# Pure functions of floats, called for every leg of every exposure view: memoized
# (CPU, 2026-10-02). Errors (non-finite v) are raised, never cached.
@lru_cache(maxsize=65_536)
def swing_loss_per_share(v: float, sigmas: float, scale: float, *, sigma: float = 3.4,
                         clamp: float = 0.02) -> float:
    """``L_n(v)``: fall in the held side's fair value under an ``sigmas``-sigma adverse
    national swing. ``v`` = side-relative fair value (YES: p, NO: 1 - p)."""
    if not math.isfinite(v):
        raise ValueError(f"fair value must be finite, got {v!r}")
    lo, hi = clamp, 1.0 - clamp
    vc = min(max(v, lo), hi)
    k = sigmas * sigma / scale
    return vc - _N.cdf(_N.inv_cdf(vc) - k)


def leg_charge(shares: float, cost: float, v: float | None, sigmas: float, scale: float,
               limits: RiskLimits) -> float:
    """Swing charge of a holding/leg: ``max(min(shares * L_n(v), cost), floor * cost)``
    (``d_swing_cap_at_cost``; rollback: no ``min``). Without a usable fair value the full
    cost is charged (conservative fallback)."""
    q = abs(shares)
    if v is None or not math.isfinite(v):
        return cost
    per = swing_loss_per_share(v, sigmas, scale, sigma=limits.d_swing_sigma,
                               clamp=limits.d_swing_p_clamp)
    loss = q * per
    if limits.d_swing_cap_at_cost:
        loss = min(loss, cost)  # a long leg can never lose more than its cost basis
    return max(loss, limits.d_swing_cost_floor * cost)


@lru_cache(maxsize=65_536)
def swing_gain_per_share(v: float, sigmas: float, scale: float, *,
                         sigma: float = 3.4) -> float:
    """``G_n(v)``: rise in the held side's fair value under an ``sigmas``-sigma national
    swing in its FAVOUR. ``v`` is NOT clamped (clamping a 0.995 leg to 0.98 would
    over-credit it); it is only kept inside (0, 1) for the inverse CDF."""
    if not math.isfinite(v):
        raise ValueError(f"fair value must be finite, got {v!r}")
    if v <= 0.0 or v >= 1.0:
        return 0.0
    k = sigmas * sigma / scale
    return _N.cdf(_N.inv_cdf(v) + k) - v


def hedge_credit(shares: float, cost: float, v: float | None, sigmas: float, scale: float,
                 limits: RiskLimits) -> float:
    """Offset credited to a leg that GAINS in the scenario's swing
    (``d_swing_hedge_credit="gain"``): ``min(shares * G_n(v), leg_charge(...))``, so never
    more than the ``"loss"`` rule credits. Without a usable fair value: no credit.
    Non-decreasing in ``|shares|`` and ``cost`` (min of non-decreasing functions)."""
    if v is None or not math.isfinite(v):
        return 0.0
    gain = abs(shares) * swing_gain_per_share(v, sigmas, scale, sigma=limits.d_swing_sigma)
    return min(gain, leg_charge(shares, cost, v, sigmas, scale, limits))
