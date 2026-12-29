"""Factories shared by election tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sigcup.core.models import Office, RaceKey
from sigcup.election.priors import LateCountPrior, LateCountPriors
from sigcup.election.results import RaceResult, race_key

T0 = datetime(2026, 11, 4, 0, 0, tzinfo=UTC)  # 7 PM ET Nov 3
SEN_PA = race_key(Office.SENATE, "PA")
SEN_GA = race_key(Office.SENATE, "GA")


def res(
    race: RaceKey = SEN_PA,
    d: int = 5000,
    r: int = 5000,
    o: int = 0,
    *,
    expected: int | None = 10_000,
    minutes: float = 0.0,
    source: str = "test",
    reporting_pct: float | None = None,
    candidates: dict[str, tuple[str, int]] | None = None,
) -> RaceResult:
    by_cand: dict[str, int] = {}
    cparty: dict[str, str] = {}
    if candidates:
        by_cand = {n: v for n, (_, v) in candidates.items()}
        cparty = {n: p for n, (p, _) in candidates.items()}
        bp: dict[str, int] = {}
        for p, v in candidates.values():
            bp[p] = bp.get(p, 0) + v
        d, r = bp.get("D", 0), bp.get("R", 0)
        o = sum(v for p, v in bp.items() if p not in ("D", "R"))
        vbp = bp
    else:
        vbp = {"D": d, "R": r, "O": o}
    tot = d + r + o
    return RaceResult(
        race=race,
        timestamp=T0 + timedelta(minutes=minutes),
        source=source,
        total_votes=tot,
        votes_by_party=vbp,
        votes_by_candidate=by_cand,
        candidate_party=cparty,
        expected_total_votes=expected,
        expected_vote_pct=(min(100.0, 100.0 * tot / expected) if expected else None),
        reporting_pct=reporting_pct,
    )


def flat_priors(
    lean: float = 0.0, sd: float = 10.0, state_rows: dict[str, float] | None = None
) -> LateCountPriors:
    rows = [LateCountPrior("*", 0.0, 1.0, lean, sd)]
    for st, ln in (state_rows or {}).items():
        rows.append(LateCountPrior(st, 0.0, 1.0, ln, sd))
    return LateCountPriors(rows)
