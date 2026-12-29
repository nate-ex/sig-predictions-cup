"""FV v1 calibration math: log-odds helpers, the calibration stretch, the model blend.

Pure functions only. Basis: ``reports/research-historical-analysis-2026-10-01.md`` §1
(favorites underpriced / long shots overpriced; calibration slope ~1.2-1.3 on market
prices) and §"FV v1 recipe":

    raw = logit-blend(market, model)   (50/50, or 70/30 if one model / stale)
    FV  = stretch(raw, k)              (k = 1.25; capped at 1.15 if |model - market| > 0.10)

``stretch(p, k) = logistic(k * logit(p))``. ``k = 1`` is the identity (short-circuited so
the result is bit-for-bit the input), ``k > 1`` pushes probabilities away from 0.5.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

# Probabilities are clipped to [LOGIT_EPS, 1 - LOGIT_EPS] before taking log-odds so a
# degenerate 0 / 1 input cannot produce +-inf.
LOGIT_EPS = 1e-3


def logit(p: float, eps: float = LOGIT_EPS) -> float:
    q = min(1.0 - eps, max(eps, p))
    return math.log(q / (1.0 - q))


def logistic(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def stretch(
    p: float,
    k: float,
    *,
    lo: float = 0.03,
    hi: float = 0.97,
    out_lo: float = 0.005,
    out_hi: float = 0.995,
) -> float:
    """Calibration stretch ``logistic(k * logit(p))``.

    Only inputs inside ``[lo, hi]`` are stretched; extremes are returned unchanged (thin
    data there, and SIG's own long-shot pricing is idiosyncratic). Stretched outputs are
    clamped into ``[out_lo, out_hi]``. ``k == 1`` or a non-finite input returns ``p``
    unchanged.

    Note: the band edge is a discontinuity by design (spec): with k = 1.25, p = 0.970
    maps to ~0.987 while p = 0.971 stays 0.971.
    """
    if k == 1.0 or not math.isfinite(p) or not math.isfinite(k) or p < lo or p > hi:
        return p
    return min(out_hi, max(out_lo, logistic(k * logit(p))))


def logit_mean(ps: Sequence[float]) -> float:
    """Average of probabilities in log-odds space (the 'odds-space' average)."""
    if not ps:
        raise ValueError("logit_mean of an empty sequence")
    if len(ps) == 1:
        return ps[0]
    return logistic(sum(logit(p) for p in ps) / len(ps))


def logit_blend(p_market: float, p_model: float, w_model: float) -> float:
    """``logistic((1 - w) * logit(market) + w * logit(model))``; ``w <= 0`` -> market."""
    if w_model <= 0.0:
        return p_market
    w = min(1.0, w_model)
    return logistic((1.0 - w) * logit(p_market) + w * logit(p_model))
