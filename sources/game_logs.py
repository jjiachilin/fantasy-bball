"""Per-player game logs and team context built from box scores."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import date, timedelta

import pandas as pd

from predictor.formulas import Game, GameLog, Teammate, absence_absorbed, projected_minutes
from sources.fantasy_points import ScoringSystem

MIN_PRIOR_GAMES = 5
OUT_STREAK = 2  # missed this many straight team games before the run day = known out
MIN_ROTATION_MINUTES = 12.0  # absences of players projected below this are ignored
ABSORB_WINDOW = 15  # recent games used to measure how much an absence is priced in


TeamIndex = tuple[dict[tuple[str, int], set[int]], dict[tuple[int, int], str]]


def build_team_index(df: pd.DataFrame) -> TeamIndex:
    """(team, day) -> players who played, and (player, day) -> his team that day."""
    days = df["GAME_DATE"].map(lambda d: d.date().toordinal())
    played = df["MIN"].fillna(0) > 0
    rosters: dict[tuple[str, int], set[int]] = defaultdict(set)
    team_of: dict[tuple[int, int], str] = {}
    for pid, team, day, ok in zip(df["PLAYER_ID"], df["TEAM_ABBREVIATION"], days, played):
        rosters[(team, day)]  # every team game exists, even if this player sat
        if ok:
            rosters[(team, day)].add(int(pid))
            team_of[(int(pid), day)] = team
    return dict(rosters), team_of


# (player, healthy teammates incl. player, absent teammates, absent player ids, team)
TeammateInputs = tuple[Teammate, list[Teammate], list[Teammate], list[int], str]


def teammates_out_inputs(
    before: dict[int, GameLog],
    start: int,
    index: TeamIndex,
    positions: dict[int, str],
    out_streak: int = OUT_STREAK,
) -> dict[int, TeammateInputs]:
    """For each player with a known-out teammate: (player, healthy teammates, absent)."""
    rosters, team_of = index
    proj: dict[int, float] = {}
    team_players: dict[str, list[int]] = defaultdict(list)
    for pid, games in before.items():
        if len(games) >= MIN_PRIOR_GAMES:
            proj[pid] = projected_minutes(games)
            team_players[team_of[(pid, games[-1].day)]].append(pid)

    team_days: dict[str, list[int]] = defaultdict(list)
    for team, day in rosters:
        if day < start:
            team_days[team].append(day)

    out: dict[int, TeammateInputs] = {}
    for team, pids in team_players.items():
        last = sorted(team_days[team])[-out_streak:]
        if len(last) < out_streak:
            continue
        absent = [
            j for j in pids
            if proj[j] >= MIN_ROTATION_MINUTES and all(j not in rosters[(team, d)] for d in last)
        ]
        if not absent:
            continue
        healthy_ids = [i for i in pids if i not in absent]
        healthy = [Teammate(proj[i], positions.get(i)) for i in healthy_ids]
        for i in healthy_ids:
            recent = before[i][-ABSORB_WINDOW:]
            absent_i = [
                Teammate(
                    proj[j],
                    positions.get(j),
                    absence_absorbed(
                        [j not in rosters[(team_of[(i, g.day)], g.day)] for g in recent]
                    ),
                )
                for j in absent
            ]
            out[i] = (Teammate(proj[i], positions.get(i)), healthy, absent_i, absent, team)
    return out


def build_game_logs(
    df: pd.DataFrame,
    system: ScoringSystem,
    lines: dict[tuple[str, int], tuple[float, float]] | None = None,
) -> dict[int, GameLog]:
    """Game records per player, oldest first, with opponent, back-to-back, and line."""
    lines = lines or {}
    df = df.copy()
    df["DAY"] = df["GAME_DATE"].map(lambda d: d.date().toordinal())
    # A team is on a back-to-back if it also played the day before.
    team_days = set(zip(df["TEAM_ABBREVIATION"], df["DAY"]))
    df["B2B"] = [(t, d - 1) in team_days for t, d in zip(df["TEAM_ABBREVIATION"], df["DAY"])]
    df["OPP"] = df["MATCHUP"].str.split().str[-1]
    df = df[df["MIN"].fillna(0) > 0]

    cols = sorted(system.required_stats() & set(df.columns))
    logs: dict[int, GameLog] = defaultdict(list)
    for row in df[["PLAYER_ID", "DAY", "MIN", "OPP", "B2B", "TEAM_ABBREVIATION", *cols]].itertuples(
        index=False
    ):
        stats = dict(zip(cols, row[6:]))
        team_total, spread = lines.get((row[5], int(row[1])), (None, None))
        logs[int(row[0])].append(
            Game(int(row[1]), system.points(stats), float(row[2]), str(row[3]), bool(row[4]),
                 team_total, spread)
        )
    for games in logs.values():
        games.sort(key=lambda g: g.day)
    return dict(logs)


def weekly_windows(logs: dict[int, GameLog]) -> list[tuple[int, int]]:
    """(Monday, Sunday) day ordinals for every full week inside the season."""
    days = [g.day for games in logs.values() for g in games]
    first, last = date.fromordinal(min(days)), date.fromordinal(max(days))
    monday = first + timedelta(days=(7 - first.weekday()) % 7 or 7)  # skip partial week 1
    weeks = []
    while monday + timedelta(days=6) <= last:
        weeks.append((monday.toordinal(), (monday + timedelta(days=6)).toordinal()))
        monday += timedelta(days=7)
    return weeks


def league_rate(logs: Iterable[GameLog]) -> float | None:
    pts = mins = 0.0
    for log in logs:
        for g in log:
            if g.minutes:
                pts += g.points
                mins += g.minutes
    return pts / mins if mins else None


def team_game_days(rosters) -> dict[str, list[int]]:
    """Team -> sorted days it played, from build_team_index's rosters."""
    team_days: dict[str, list[int]] = defaultdict(list)
    for team, day in rosters:
        team_days[team].append(day)
    for days in team_days.values():
        days.sort()
    return team_days
