"""Ranked-choice (Maine federal races, Alaska) and multi-candidate plurality simulation.

STUB-LEVEL MODEL (v0). Documented assumptions:

- First-round shares are projected (late-count adjusted upstream) and drawn with
  independent normal noise of ``share_sd`` (fraction units) per candidate, then
  renormalized. Real errors are correlated (D vs R); fine for a stub.
- Tabulation: if a candidate has > 50% of continuing ballots, they win; otherwise the
  last-place candidate is eliminated and their ballots transfer by party affinity.
- Transfers (fractions of the eliminated candidate's ballots, rest exhaust):
  * same party -> 0.55 (split among same-party continuing candidates by share)
  * other parties, applied AT THE SAME TIME -> ``cross``: R to D 0.25, D to R 0.25,
    from I/O split 0.35 D / 0.35 R
  * exhausted: the remainder (~0.2). Rates are renormalized if they exceed 1.
  Basis: Alaska 2022 House special, Begich (R) ballots went 50% Palin (R), 29%
  Peltola (D), 21% exhausted (research report §5). A same-party second choice gets
  only ~60-70% of the non-exhausted ballots. Each draw perturbs transfer rates with
  ``transfer_sd`` so the uncertainty shows up in P(win).
- Maine: RCV for Senate and House only (not Governor, court ruling 2026). Alaska:
  top-4 general with RCV. The official RCV tabulation happens about a week later
  (AK ~15 days); SIG positions lock Nov 4 noon, so we must price the RCV outcome,
  never the first-round leader.
- Next step (research §10 item 5): fit transfers from Maine and Alaska cast-vote
  records.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class TransferAssumptions:
    same_party: float = 0.55
    cross: Mapping[tuple[str, str], float] = field(
        default_factory=lambda: {
            ("R", "D"): 0.25,
            ("D", "R"): 0.25,
            ("I", "D"): 0.35,
            ("I", "R"): 0.35,
            ("O", "D"): 0.30,
            ("O", "R"): 0.40,
            ("D", "I"): 0.30,
            ("R", "I"): 0.30,
        }
    )
    transfer_sd: float = 0.08


class MultiCandidateOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    p_win_candidate: dict[str, float]
    p_win_party: dict[str, float]
    p_decided_round1: float  # someone > 50% in round 1 (RCV) / always 1 for plurality
    n_sims: int
    method: str
    assumptions: str = ""
    extra: dict[str, float] = Field(default_factory=dict)


def _noisy_shares(
    shares: Mapping[str, float], share_sd: float, rng: random.Random
) -> dict[str, float]:
    out = {c: max(1e-6, s + rng.gauss(0.0, share_sd)) for c, s in shares.items()}
    tot = sum(out.values())
    return {c: v / tot for c, v in out.items()}


def _rcv_once(
    shares: dict[str, float],
    party: Mapping[str, str],
    ta: TransferAssumptions,
    rng: random.Random,
) -> tuple[str, bool]:
    cont = dict(shares)
    first = True
    decided_r1 = False
    while True:
        tot = sum(cont.values())
        leader = max(cont, key=lambda c: cont[c])
        if cont[leader] / tot > 0.5 or len(cont) <= 1:
            if first:
                decided_r1 = True
            return leader, decided_r1
        first = False
        loser = min(cont, key=lambda c: cont[c])
        pool = cont.pop(loser)
        lp = party.get(loser, "O")
        by_party: dict[str, list[str]] = {}
        for c in cont:
            by_party.setdefault(party.get(c, "O"), []).append(c)
        # Same-party AND cross-party transfers apply together; the rest exhausts.
        rates = {
            tp: min(
                1.0,
                max(
                    0.0,
                    (ta.same_party if tp == lp else ta.cross.get((lp, tp), 0.15))
                    + rng.gauss(0.0, ta.transfer_sd),
                ),
            )
            for tp in by_party
        }
        tot_rate = sum(rates.values())
        if tot_rate > 1.0:
            rates = {k: v / tot_rate for k, v in rates.items()}
        for tp, cands in by_party.items():
            psum = sum(cont[c] for c in cands)
            for c in cands:
                cont[c] += pool * rates[tp] * cont[c] / psum


def simulate_rcv(
    first_round: Mapping[str, float],
    party: Mapping[str, str],
    *,
    share_sd: float = 0.02,
    transfers: TransferAssumptions | None = None,
    n_sims: int = 4000,
    seed: int = 7,
) -> MultiCandidateOutcome:
    """P(win) per candidate and party for an RCV race from projected first-round shares."""
    ta = transfers or TransferAssumptions()
    rng = random.Random(seed)
    wins: dict[str, int] = dict.fromkeys(first_round, 0)
    decided = 0
    for _ in range(n_sims):
        w, d1 = _rcv_once(_noisy_shares(first_round, share_sd, rng), party, ta, rng)
        wins[w] += 1
        decided += d1
    pc = {c: n / n_sims for c, n in wins.items()}
    pp: dict[str, float] = {}
    for c, p in pc.items():
        pp[party.get(c, "O")] = pp.get(party.get(c, "O"), 0.0) + p
    return MultiCandidateOutcome(
        p_win_candidate=pc,
        p_win_party=pp,
        p_decided_round1=decided / n_sims,
        n_sims=n_sims,
        method="rcv-mc",
        assumptions=f"same_party={ta.same_party} transfer_sd={ta.transfer_sd} share_sd={share_sd}",
    )


def simulate_plurality(
    shares: Mapping[str, float],
    party: Mapping[str, str],
    *,
    share_sd: float = 0.02,
    n_sims: int = 4000,
    seed: int = 7,
) -> MultiCandidateOutcome:
    """Plurality winner MC for real three-way races (e.g. MI Gov with Duggan I)."""
    rng = random.Random(seed)
    wins: dict[str, int] = dict.fromkeys(shares, 0)
    for _ in range(n_sims):
        s = _noisy_shares(shares, share_sd, rng)
        wins[max(s, key=lambda c: s[c])] += 1
    pc = {c: n / n_sims for c, n in wins.items()}
    pp: dict[str, float] = {}
    for c, p in pc.items():
        pp[party.get(c, "O")] = pp.get(party.get(c, "O"), 0.0) + p
    return MultiCandidateOutcome(
        p_win_candidate=pc,
        p_win_party=pp,
        p_decided_round1=1.0,
        n_sims=n_sims,
        method="plurality-mc",
    )
