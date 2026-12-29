"""Curated, sourced race flags (RCV, runoff, third party, fusion) for 2026 races.

Conservative by design. A flag set True when it shouldn't be only blocks sign inversion
and lets fair value skip the P(D) + P(R) = 1 projection. A flag left False when it
should be True could make us price a three-way race as two-way. So when in doubt we
set it True and explain why in the note.

Research done 2026-10-01 with web search, mostly Wikipedia, Ballotpedia, and news.
State election-office pages were NOT checked. Confidence is noted per entry. Nate
should spot-check before verifying any flagged row.

Rules by state
--------------
- RCV (general election): Maine federal races only (Senate, House). A Maine court
  ruled in April 2026 that RCV for governor is unconstitutional, so ME Governor is
  plurality (pressherald.com 2026-07-01 fact brief). Alaska runs a top-4 primary and an
  RCV general. The 2024 repeal failed 49.9-50.1, and a new repeal on the Nov 2026
  ballot does not affect the 2026 races (ballotpedia "Alaska Repeal Top-Four RCV
  Initiative (2026)"; fairvote.org 2026 list). High confidence.
- Runoff: Georgia requires a majority in the general; runoff Dec 1, 2026
  (ballotpedia GA Senate 2026; ballotpedia "Runoff election"). Senate: high
  confidence; Governor: medium. Louisiana Senate: closed party primaries (May/June),
  then a PLURALITY general with no runoff (thegreenpapers.com/G26/LA), so not
  flagged. Mississippi: plurality for federal races (mississippitoday.org
  2026-09-15). Vermont Governor: if no one gets >50%, the Legislature picks
  (VT Const. ch. II §47), flagged as runoff-like.
- Fusion: NY and CT use full fusion (separate party lines). VT and OR use partial
  fusion (one listing showing several parties) (wikipedia "Electoral fusion in the
  United States", medium). As of 10-01, no in-scope race has one candidate on both the
  D and R lines (NY Gov: Hochul D+WFP vs Blakeman R+Con; CT Gov: Lamont D+WFP vs Fazio
  R+Independent; NY-17: Lawler R+Con). Flagged anyway so that inversion stays blocked
  and the ballot lines get checked.
"""

from __future__ import annotations

from dataclasses import dataclass

from sigcup.core.models import Office, RaceKey


@dataclass(frozen=True, slots=True)
class RaceFlags:
    rcv: bool = False
    runoff: bool = False
    third_party: bool = False
    fusion: bool = False
    note: str = ""


_RCV_STATES_ALL = frozenset({"AK"})
_RCV_FEDERAL_ONLY = frozenset({"ME"})  # Senate + House; NOT governor (court ruling 2026)
_RUNOFF_STATES = frozenset({"GA"})
_FUSION_STATES = frozenset({"NY", "CT", "VT", "OR"})

# (office, state, district) -> (third_party, note). Sources in each note.
_THIRD_PARTY: dict[tuple[Office, str, int | None], str] = {
    (Office.SENATE, "NE", None): (
        "NO DEMOCRATIC NOMINEE (Burbank removed from ballot Jul 21, not replaced); "
        "Ricketts R vs Osborn I. SIG lists the independent as 'Nonpartisan'. "
        "[wikipedia 2026 US Senate election in Nebraska; high]"
    ),
    (Office.SENATE, "SD", None): (
        "NO DEMOCRATIC NOMINEE (Beaudion withdrew Aug 4); Rounds R vs Bengs I "
        "[nbcnews rcna590883; high]"
    ),
    (Office.SENATE, "ID", None): (
        "NO DEMOCRATIC NOMINEE (Roth withdrew Jul 28); Risch R vs Achilles I "
        "[spokesman.com 2026-07-29; high]"
    ),
    (Office.SENATE, "MT", None): (
        "3-way: Alme R, Bankhead D, Bodnar I (Tester-backed) "
        "[wikipedia 2026 US Senate election in Montana; high]"
    ),
    (Office.SENATE, "FL", None): (
        "special (Class 3) election; Moody R, Nixon D, Gillespie I: independent's "
        "viability unverified, flagged conservatively [wikipedia; medium]"
    ),
    (Office.GOVERNOR, "MI", None): (
        "Duggan I polling 21-26% vs Benson D, James R [wlns.com; high]"
    ),
    (Office.GOVERNOR, "RI", None): (
        "Ken Block I vs Foulkes D, Guckian R [wikipedia 2026 RI gubernatorial; high]"
    ),
    (Office.GOVERNOR, "ME", None): (
        "Rick Bennett I vs Pingree D, Charles R; plurality (no RCV for governor) "
        "[pressherald.com 2026-07-01; high]"
    ),
    (Office.GOVERNOR, "FL", None): (
        "Pizzo NPA vs Donalds R, Jolly D [pbs.org newshour; high]"
    ),
    (Office.GOVERNOR, "ID", None): (
        "Stegner I vs Little R, Pickens D: viability unverified [wikipedia; medium]"
    ),
}

_EXTRA_NOTES: dict[tuple[Office, str, int | None], str] = {
    (Office.SENATE, "AK", None): (
        "RCV; two Republicans named Dan Sullivan in the field (name-match hazard) "
        "[wikipedia 2026 AK Senate; high]"
    ),
    (Office.GOVERNOR, "AK", None): "RCV general; 1 D vs 3 R in top-4 [wikipedia; high]",
    (Office.GOVERNOR, "VT", None): (
        "if nobody tops 50% the Legislature picks the governor (VT Const. ch. II §47)"
    ),
    (Office.SENATE, "GA", None): "runoff Dec 1 2026 if no majority [ballotpedia; high]",
    (Office.GOVERNOR, "GA", None): "majority required, runoff possible [ballotpedia; medium]",
    (Office.HOUSE, "NY", 17): "Lawler R+Conservative lines; WFP line unclear [ballotpedia; low]",
    (Office.HOUSE, "NY", 13): "fusion state; ballot lines not checked",
    (Office.SENATE, "LA", None): "plurality general after closed primaries; no runoff",
}


def flags_for(race: RaceKey) -> RaceFlags:
    """Flags for one race. Chamber-control markets carry no race flags."""
    if race.office is Office.CHAMBER:
        return RaceFlags()
    key = (race.office, race.state, race.district if race.office is Office.HOUSE else None)
    st = race.state
    rcv = st in _RCV_STATES_ALL or (
        st in _RCV_FEDERAL_ONLY and race.office in (Office.SENATE, Office.HOUSE)
    )
    runoff = st in _RUNOFF_STATES or (st == "VT" and race.office is Office.GOVERNOR)
    fusion = st in _FUSION_STATES
    notes = [n for n in (_THIRD_PARTY.get(key), _EXTRA_NOTES.get(key)) if n]
    return RaceFlags(
        rcv=rcv,
        runoff=runoff,
        third_party=key in _THIRD_PARTY,
        fusion=fusion,
        note="; ".join(notes),
    )


def no_major_nominee(race: RaceKey) -> bool:
    """True where a major party has no nominee (its SIG market should resolve NO)."""
    note = _THIRD_PARTY.get(
        (race.office, race.state, race.district if race.office is Office.HOUSE else None), ""
    )
    return note.startswith("NO DEMOCRATIC NOMINEE")
