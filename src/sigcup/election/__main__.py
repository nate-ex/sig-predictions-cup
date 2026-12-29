"""Election-night CLI: ``python -m sigcup.election --help``.

Commands are offline-only (no SIG calls, no orders):
  build-priors       rebuild data/election/late_count_priors.csv from the research timeseries
  replay score       score the model on a historical night and write the report
  replay run         stream a night at N x speed and print projections (rehearsal view)
  paper-replay       PAPER rehearsal: bridge -> sweep bot -> risk (paper) on 2020/2024
  clarity-parse      parse a Clarity detail.xml / detailxml.zip and print the races
"""

from __future__ import annotations

import asyncio
from datetime import UTC, timedelta
from pathlib import Path
from typing import Annotated

import typer

from sigcup.election.priors import (
    DEFAULT_PRIORS_PATH,
    REPO_ROOT,
    LateCountPriors,
    build_priors,
    load_nyt_timeseries,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)
replay_app = typer.Typer(no_args_is_help=True)
app.add_typer(replay_app, name="replay")


@app.command("build-priors")
def build_priors_cmd(
    out: Path = DEFAULT_PRIORS_PATH,
    exclude_year: Annotated[
        list[int] | None, typer.Option(help="leave a year out (back-tests)")
    ] = None,
    weight_2020: float = typer.Option(1.0, help="2020 weight (COVID-era mail; 2024 weight is 2)"),
) -> None:
    pri = build_priors(
        load_nyt_timeseries(),
        exclude_years=exclude_year or [],
        year_weights={2020: weight_2020, 2024: 2.0},
        source="nyt_timeseries 2020(w1)+2024(w2), research one-off pull; research report §5",
    )
    pri.save(out)
    typer.echo(f"wrote {out} ({len(pri.rows())} rows, {len(pri.states())} states)")


@replay_app.command("score")
def replay_score(
    year: int = typer.Option(..., help="2020 or 2024 (2022 with --timeseries)"),
    ev_noise: float = 0.05,
    seed: int = 1,
    out_dir: Path = REPO_ROOT / "reports",
    in_sample: bool = typer.Option(False, help="use priors that include the replayed year"),
    timeseries: Annotated[
        Path | None,
        typer.Option(help="replay snapshots (NYT schema); 2022: output of `replay import-ddhq`"),
    ] = None,
) -> None:
    from sigcup.election.priors import NYT_TIMESERIES
    from sigcup.election.replay import run_replay, write_report

    rep = run_replay(year, ev_noise=ev_noise, seed=seed, out_of_sample=not in_sample,
                     timeseries=timeseries or NYT_TIMESERIES)
    path = write_report(rep, out_dir)
    full = rep.variants[0]
    for lab in ("21:00 ET", "+1d 00:00 ET", "+1d 06:00 ET", "+1d 12:00 ET"):
        typer.echo(
            f"{lab:>14}  Brier(close)={full.brier_close[lab]:.4f}  all={full.brier_all[lab]:.4f}"
        )
    typer.echo(f"wrote {path}")


@replay_app.command("import-ddhq")
def replay_import_ddhq(
    src: Annotated[
        Path | None, typer.Argument(help="dir of Votes Pro CSVs (default ddhq_2022/)")
    ] = None,
    out: Path | None = None,
    year: int = 2022,
    increments: bool = typer.Option(False, help="votes column holds per-drop increments"),
) -> None:
    """Convert DDHQ Votes Pro exports into a replay timeseries (see replay2022.py)."""
    from sigcup.election.replay2022 import (
        DDHQ_2022_DIR,
        DDHQ_2022_TIMESERIES,
        import_votes_pro_dir,
    )

    dst = out or DDHQ_2022_TIMESERIES
    rep = import_votes_pro_dir(src or DDHQ_2022_DIR, dst, year=year, cumulative=not increments)
    typer.echo(f"{rep.files} files, {rep.rows_in} rows -> {rep.races} races, "
               f"{rep.snapshots} snapshots; dropped naive-ts {rep.dropped_naive_ts}, "
               f"non-monotonic {rep.dropped_non_monotonic}")
    if rep.races_without_dr:
        typer.echo(f"races without both D and R (not replayable): {rep.races_without_dr}")
    typer.echo(f"wrote {dst}")


@replay_app.command("run")
def replay_run(
    year: int = typer.Option(..., help="2020 or 2024"),
    speed: float = typer.Option(600.0, help="simulated seconds per real second"),
    start_hour_et: int = 19,
    hours: float = 18.0,
    top: int = 12,
) -> None:
    """Rehearsal view: stream the night through ResultsHub -> RaceModel and print the
    closest races every few simulated minutes."""
    from sigcup.election.model import RaceModel
    from sigcup.election.replay import (
        ELECTION_DAY,
        NytReplaySource,
        TimeWarpClock,
        load_pre_election_priors,
        load_replay_races,
    )
    from sigcup.election.results import ResultsHub, SnapshotGuard

    races = load_replay_races(year)
    pri = build_priors(load_nyt_timeseries(), exclude_years=[year])
    model = RaceModel(pri)
    pre = load_pre_election_priors(year)
    start = ELECTION_DAY[year].replace(hour=start_hour_et).astimezone(UTC)
    clock = TimeWarpClock(start, speed)
    src = NytReplaySource(races, clock, year)
    hub = ResultsHub([src], now=clock.now, guard=SnapshotGuard())

    async def main() -> None:
        end = start + timedelta(hours=hours)
        while clock.now() < end:
            await hub.poll_once(src)
            projs = []
            for rr in races:
                res = hub.best(rr.race)
                pr = model.project(rr.race, res, pre.get(rr.race), suspect=hub.is_suspect(rr.race))
                projs.append(pr)
            projs = [p for p in projs if p.counted_fraction > 0]
            projs.sort(key=lambda p: abs(p.p_d - 0.5))
            typer.echo(
                f"--- {clock.now().astimezone(ELECTION_DAY[year].tzinfo):%a %H:%M ET}  "
                f"races reporting: {len(projs)}/{len(races)}"
            )
            for p in projs[:top]:
                typer.echo(
                    f"  {p.race.label:<14} counted {p.counted_fraction:5.0%}  now "
                    f"{(p.current_margin_d or 0):+6.1f}  proj {p.projected_margin_d:+6.1f} "
                    f"± {p.sd:4.1f}  P(D) {p.p_d:.3f}"
                )
            await asyncio.sleep(max(0.5, 600.0 / speed))

    asyncio.run(main())


@app.command("paper-replay")
def paper_replay_cmd(
    year: Annotated[list[int] | None, typer.Option(help="2020 / 2024 (repeatable)")] = None,
    scenario: Annotated[
        list[str] | None, typer.Option(help="headline / sharp / latency (repeatable)")
    ] = None,
    sources: Annotated[list[int] | None, typer.Option(help="1 and/or 2")] = None,
    lag: Annotated[list[float] | None, typer.Option(help="SIG lag in minutes (repeatable)")] = None,
    depth: float = 1_500.0,
    bankroll: float = 100_000.0,
    out_dir: Path = REPO_ROOT / "reports",
    write: bool = typer.Option(True, help="write reports/election-paper-replay-<date>.md"),
) -> None:
    """PAPER rehearsal: replay a night through bridge -> sweep bot -> risk manager
    (paper, no write clients) against simulated SIG books; report simulated P&L."""
    from sigcup.election.paper_replay import (
        SCENARIOS,
        PaperReplayConfig,
        quiet_logs,
        run_matrix,
        write_report,
    )

    quiet_logs()
    base = PaperReplayConfig(depth=depth, bankroll=bankroll)
    res = run_matrix(year or [2020, 2024], scenario or list(SCENARIOS), sources or [1, 2],
                     base, progress=typer.echo, lags=lag or [0.0, 2.0, 10.0])
    if write:
        typer.echo(f"wrote {write_report(res, out_dir)}")


@app.command("clarity-parse")
def clarity_parse(path: Path, state: str) -> None:
    from sigcup.election.clarity import parse_clarity_detail_xml, unzip_detail_xml

    raw = path.read_bytes()
    if path.suffix == ".zip":
        raw = unzip_detail_xml(raw)
    for r in parse_clarity_detail_xml(raw, state):
        m = r.margin_d
        typer.echo(
            f"{r.race.label:<14} votes {r.total_votes:>9,}  "
            f"D-R {'' if m is None else f'{m:+.2f}'}  "
            f"precincts {r.reporting_pct}%  counties {len(r.counties)}  @ {r.timestamp.isoformat()}"
        )


def _check_priors() -> None:  # used by tests to make sure the committed CSV loads
    LateCountPriors.load(DEFAULT_PRIORS_PATH)


if __name__ == "__main__":
    app()
