"""Backtest player-value prediction methods (scoring.py) on past NBA seasons.

League-agnostic: game logs come from public NBA box scores (stats.nba.com via
nba_api), and fantasy points are computed with a swappable rule set from
fantasy_points.py. No ESPN login needed.

For each Monday-Sunday week (like a fantasy matchup), every method predicts each
player's remaining games using ONLY games played before the run day (plus the
previous season, for methods that use it). With --protocol daily (default) every day
of the week is a run day, like running the live tool each morning; with --protocol
weekly only Mondays are. Predictions are scored against what the player actually
scored through Sunday. See the README's "Backtesting Methodology" section.

To isolate prediction quality from schedule/injury luck, the prediction for each
game the player actually played that week is summed, and only players with >= 1
game that week and >= MIN_PRIOR_GAMES earlier games count.

Per-game adjustments (opponent, back-to-back) are fitted each week from games
already played and tested on top of the --adjust methods, as "+opp", "+b2b" and
"+opp+b2b" variants.

Teammates out (no hindsight): a rotation player who missed his team's last
OUT_STREAK games before Monday counts as "known out" for the whole week, the way an
injury report reads on Monday. His minutes are redistributed to teammates by each
TeammatesOutModel in scoring.py, tested as "+tm ..." variants of the --adjust methods.

Vegas lines: pre-game spreads and totals from ESPN's public odds API (median across
sportsbooks, live-odds feeds excluded), cached to data/. Each VegasModel in
scoring.py is tested as "+vegas ..." variants of the --adjust methods.

Each week, players are split into "roster-caliber" (the top --pool-size by average
so far) and the "streaming pool" (everyone below), where add/drops happen.

    python backtest.py
    python backtest.py --seasons 2022-23 2023-24 2024-25 --scoring yahoo_default
    python backtest.py --methods "season avg" "shrink n=5 f=0.15"
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import statistics
from collections.abc import Iterable
from datetime import date, timedelta
import math
from pathlib import Path

import truststore

truststore.inject_into_ssl()

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fantasy_points import DEFAULT_SYSTEM, SYSTEMS, ScoringSystem, get_scoring_system
from scoring import (
    DEFAULT_METHOD,
    METHODS,
    Context,
    Game,
    GameAdjustments,
    GameLog,
    TEAMMATES_OUT_MODELS,
    VEGAS_MODELS,
    PredictionMethod,
    Teammate,
    absence_absorbed,
    fit_game_adjustments,
    get_method,
    projected_minutes,
)

MIN_PRIOR_GAMES = 5
BOOTSTRAP_RESAMPLES = 2000
TOP_STREAMERS = 10
CACHE_DIR = Path(__file__).parent / "data"
DEFAULT_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
ADJUSTMENT_VARIANTS = {"+opp": (True, False), "+b2b": (False, True), "+opp+b2b": (True, True)}
OUT_STREAK = 2  # missed this many straight team games before Monday = known out
MIN_ROTATION_MINUTES = 12.0  # absences of players projected below this are ignored
ABSORB_WINDOW = 15  # recent games used to measure how much an absence is priced in
FRESH_ABSENCE_MINUTES = 8.0  # unabsorbed vacated minutes that mark a "teammate out" week
EXPERIENCE_BUCKETS = [(5, 14, "5-14 games"), (15, 29, "15-29 games"), (30, 10**6, "30+ games")]


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[-2:]}"


def load_season_box_scores(season: str) -> pd.DataFrame:
    """Every regular-season player-game for a season, cached to data/ after first fetch."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"player_games_{season}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["GAME_DATE"])

    from nba_api.stats.endpoints import leaguegamelog

    df = leaguegamelog.LeagueGameLog(
        season=season,
        player_or_team_abbreviation="P",
        season_type_all_star="Regular Season",
        timeout=60,
    ).get_data_frames()[0]
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df.to_csv(cache, index=False)
    return df


ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_ODDS = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/"
    "events/{id}/competitions/{id}/odds"
)
ESPN_TO_NBA = {"NY": "NYK", "SA": "SAS", "GS": "GSW", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
FETCH_THREADS = 8


def _get_json(url: str, **params) -> dict:
    import requests

    for attempt in range(3):
        try:
            r = requests.get(url, params=params or None, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 2:
                raise
    return {}


def _home_spread_and_total(odds: dict, home: str, away: str) -> tuple[float | None, float | None]:
    """Median pre-game line across sportsbooks: (home team's spread, game total)."""
    spreads, totals = [], []
    for item in odds.get("items", []):
        if "live" in item.get("provider", {}).get("name", "").lower():
            continue
        if item.get("overUnder"):
            totals.append(float(item["overUnder"]))
        details = (item.get("details") or "").split()
        if details and details[0].upper() in ("EVEN", "PK", "PICK"):
            spreads.append(0.0)
        elif len(details) == 2:
            try:
                fav, line = ESPN_TO_NBA.get(details[0], details[0]), float(details[1])
            except ValueError:
                continue
            if fav == home:
                spreads.append(line)
            elif fav == away:
                spreads.append(-line)
    return (
        statistics.median(spreads) if spreads else None,
        statistics.median(totals) if totals else None,
    )


def load_vegas_lines(season: str, game_dates: list[date]) -> pd.DataFrame:
    """Pre-game line per game: DAY, HOME, AWAY, HOME_SPREAD, TOTAL. Cached to data/."""
    cache = CACHE_DIR / f"vegas_lines_{season}.csv"
    if cache.exists():
        return pd.read_csv(cache)

    def games_on(d: date) -> list[tuple[int, str, str, str]]:
        events = _get_json(ESPN_SCOREBOARD, dates=d.strftime("%Y%m%d")).get("events", [])
        out = []
        for e in events:
            teams = {c["homeAway"]: c["team"]["abbreviation"] for c in e["competitions"][0]["competitors"]}
            out.append((d.toordinal(), e["id"],
                        ESPN_TO_NBA.get(teams["home"], teams["home"]),
                        ESPN_TO_NBA.get(teams["away"], teams["away"])))
        return out

    def line_for(game: tuple[int, str, str, str]) -> dict:
        day, eid, home, away = game
        try:
            spread, total = _home_spread_and_total(_get_json(ESPN_ODDS.format(id=eid)), home, away)
        except Exception:
            spread = total = None
        return {"DAY": day, "HOME": home, "AWAY": away, "HOME_SPREAD": spread, "TOTAL": total}

    print(f"{season}: fetching Vegas lines for {len(game_dates)} dates from ESPN (one-time)...")
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        games = [g for day in pool.map(games_on, game_dates) for g in day]
        rows = list(pool.map(line_for, games))
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def team_lines(lines: pd.DataFrame) -> dict[tuple[str, int], tuple[float, float]]:
    """(team, day) -> (implied team total, team spread) for games with a full line."""
    out = {}
    for row in lines.dropna(subset=["HOME_SPREAD", "TOTAL"]).itertuples(index=False):
        for team, spread in ((row.HOME, row.HOME_SPREAD), (row.AWAY, -row.HOME_SPREAD)):
            out[(team, int(row.DAY))] = (row.TOTAL / 2 - spread / 2, float(spread))
    return out


def load_positions() -> dict[int, str]:
    """NBA.com position ("G", "F-C", ...) for every player ever, cached to data/."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / "player_positions.csv"
    if not cache.exists():
        from nba_api.stats.endpoints import playerindex

        df = playerindex.PlayerIndex(historical_nullable="1", timeout=60).get_data_frames()[0]
        df[["PERSON_ID", "POSITION"]].to_csv(cache, index=False)
    df = pd.read_csv(cache).dropna()
    return dict(zip(df["PERSON_ID"].astype(int), df["POSITION"].astype(str)))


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


HORIZON_BUCKETS = [(0, 1, "0-1 days ahead"), (2, 3, "2-3 days ahead"), (4, 6, "4-6 days ahead")]
VEGAS_MAX_HORIZON = 1  # lines are posted about a day ahead; farther games get none
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _acc() -> list:
    return [0.0, 0.0, 0]  # sum |err|, sum err, count


def _add(acc: list, err: float) -> None:
    acc[0] += abs(err)
    acc[1] += err
    acc[2] += 1


class SeasonResult:
    """Running error totals for one season (samples are too many to keep)."""

    def __init__(self) -> None:
        # Rest-of-week totals: slice -> method -> acc. Slices: "all", player group,
        # experience bucket, teammate-out status, "run Mon".."run Sun".
        self.totals: dict = defaultdict(lambda: defaultdict(_acc))
        # Single games: "next game" or a days-ahead bucket -> method -> acc.
        self.games: dict = defaultdict(lambda: defaultdict(_acc))
        # Per-week sums for the bootstrap: method -> week -> sum |err|.
        self.week_abs: dict = defaultdict(lambda: defaultdict(float))
        self.week_abs_next: dict = defaultdict(lambda: defaultdict(float))
        self.week_n: dict[int, int] = defaultdict(int)
        self.rank_corr: dict[str, list[float]] = defaultdict(list)
        self.top_streamers: dict[str, list[float]] = defaultdict(list)
        self.weeks = 0


def _vegas_visible(g: Game, run: int) -> Game:
    if g.day - run <= VEGAS_MAX_HORIZON:
        return g
    return g._replace(team_total=None, spread=None)


def collect_season(
    logs: dict[int, GameLog],
    prior_logs: dict[int, GameLog],
    methods: list[PredictionMethod],
    adjust: list[str],
    pool_size: int,
    index: TeamIndex,
    positions: dict[int, str],
    out_streak: int = OUT_STREAK,
    oracle: bool = False,
    daily: bool = True,
) -> SeasonResult:
    """Every run day (each day of the week if `daily`, else Mondays only), predict each
    player's remaining games through Sunday from the games played before that day."""
    result = SeasonResult()
    prior_rate = league_rate(prior_logs.values())
    rosters = index[0]

    for week_idx, (start, end) in enumerate(weekly_windows(logs)):
        result.weeks += 1
        for run in range(start, end + 1) if daily else [start]:
            before = {pid: [g for g in games if g.day < run] for pid, games in logs.items()}
            rate_now = league_rate(before.values())
            ctx_rate = rate_now if rate_now is not None else prior_rate
            adjustments: GameAdjustments = fit_game_adjustments(before.values())
            tm_inputs = teammates_out_inputs(before, run, index, positions, out_streak)

            week = []
            for pid, games in logs.items():
                prior = before[pid]
                target = [g for g in games if run <= g.day <= end]
                if len(prior) >= MIN_PRIOR_GAMES and target:
                    week.append((sum(g.points for g in prior) / len(prior), pid, prior, target))
            if not week:
                continue
            week.sort(key=lambda w: w[0], reverse=True)
            run_slice = "run " + WEEKDAYS[date.fromordinal(run).weekday()]

            preds: dict[str, list[float]] = defaultdict(list)  # predicted pts/game
            streamers: list[int] = []
            actual_avgs: list[float] = []
            for rank, (_, pid, prior, target) in enumerate(week):
                group = "roster-caliber" if rank < pool_size else "streaming pool"
                if group == "streaming pool":
                    streamers.append(rank)
                bucket = next(b for lo, hi, b in EXPERIENCE_BUCKETS if lo <= len(prior) <= hi)
                tm = tm_inputs.get(pid)
                fresh = tm and sum(a.minutes * (1 - a.absorbed) for a in tm[2]) >= FRESH_ABSENCE_MINUTES
                slices = ("all", group, bucket, "teammate out" if fresh else "no teammate out",
                          run_slice)
                ctx = Context(prior_season=prior_logs.get(pid), league_rate=ctx_rate)
                actual = [g.points for g in target]
                actual_total = sum(actual)
                actual_avgs.append(actual_total / len(target))
                horizons = [
                    next(b for lo, hi, b in HORIZON_BUCKETS if lo <= g.day - run <= hi)
                    for g in target
                ]
                result.week_n[week_idx] += 1

                for m in methods:
                    per_game = m(prior, run, ctx)
                    variants = {m.name: [per_game] * len(target)}
                    if m.name in adjust:
                        opp = [adjustments.factor(g, True, False) for g in target]
                        for suffix, (use_opp, use_b2b) in ADJUSTMENT_VARIANTS.items():
                            variants[m.name + " " + suffix] = [
                                per_game * adjustments.factor(g, use_opp, use_b2b) for g in target
                            ]
                        for model in TEAMMATES_OUT_MODELS:
                            if not tm:
                                factors = [1.0] * len(target)
                            elif oracle:  # hindsight: boost only games the teammate missed
                                player_t, healthy, absent, absent_ids, team = tm
                                factors = [
                                    model.factor(player_t, healthy, [
                                        a for a, j in zip(absent, absent_ids)
                                        if j not in rosters.get((team, g.day), {j})
                                    ])
                                    for g in target
                                ]
                            else:
                                factors = [model.factor(*tm[:3])] * len(target)
                            variants[f"{m.name} +{model.label}"] = [per_game * f for f in factors]
                            variants[f"{m.name} +opp+{model.label}"] = [
                                per_game * f * o for f, o in zip(factors, opp)
                            ]
                        proj_min = projected_minutes(prior)
                        for vm in VEGAS_MODELS:
                            vf = [vm.factor(_vegas_visible(g, run), prior, proj_min) for g in target]
                            variants[f"{m.name} +{vm.label}"] = [per_game * f for f in vf]
                            variants[f"{m.name} +opp+{vm.label}"] = [
                                per_game * f * o for f, o in zip(vf, opp)
                            ]
                    for name, p in variants.items():
                        total_err = sum(p) - actual_total
                        for sl in slices:
                            _add(result.totals[sl][name], total_err)
                        _add(result.games["next game"][name], p[0] - actual[0])
                        for pg, a, h in zip(p, actual, horizons):
                            _add(result.games[h][name], pg - a)
                        result.week_abs[name][week_idx] += abs(total_err)
                        result.week_abs_next[name][week_idx] += abs(p[0] - actual[0])
                        preds[name].append(sum(p) / len(p))

            if len(actual_avgs) >= 10:
                for name, p in preds.items():
                    result.rank_corr[name].append(spearmanr(p, actual_avgs).statistic)
            if len(streamers) >= TOP_STREAMERS:
                for name, p in preds.items():
                    top = sorted(streamers, key=lambda i: p[i], reverse=True)[:TOP_STREAMERS]
                    result.top_streamers[name].append(_mean([actual_avgs[i] for i in top]))

    return result


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(errs: list[float]) -> tuple[float, float, float]:
    mae = sum(abs(e) for e in errs) / len(errs)
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    return mae, rmse, sum(errs) / len(errs)


def paired_bootstrap(
    week_abs_err: dict[str, dict[tuple, float]],
    week_counts: dict[tuple, int],
    baseline: str,
    rng: np.random.Generator,
) -> dict[str, tuple[float, float, float]]:
    """MAE difference (method - baseline) with a 95% CI, resampling whole weeks.

    Both methods are scored on the same resampled weeks, so shared week-to-week
    noise cancels and only the difference between methods is left.
    """
    weeks = sorted(week_counts)
    counts = np.array([week_counts[w] for w in weeks], dtype=float)
    base = np.array([week_abs_err[baseline][w] for w in weeks])
    idx = rng.integers(0, len(weeks), size=(BOOTSTRAP_RESAMPLES, len(weeks)))
    n = counts[idx].sum(axis=1)
    base_mae = base[idx].sum(axis=1) / n
    out = {}
    for name, per_week in week_abs_err.items():
        err = np.array([per_week[w] for w in weeks])
        diff = err[idx].sum(axis=1) / n - base_mae
        point = err.sum() / counts.sum() - base.sum() / counts.sum()
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out[name] = (point, lo, hi)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--seasons", nargs="+", default=DEFAULT_SEASONS, help="NBA seasons, e.g. 2024-25."
    )
    parser.add_argument(
        "--scoring",
        default=DEFAULT_SYSTEM,
        choices=sorted(SYSTEMS),
        help=f"Fantasy point rules from fantasy_points.py (default: {DEFAULT_SYSTEM}).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        metavar="NAME",
        help="Prediction methods from scoring.py to compare (default: all).",
    )
    parser.add_argument(
        "--adjust",
        nargs="*",
        default=[DEFAULT_METHOD],
        metavar="NAME",
        help="Methods to also test with opponent/back-to-back adjustments.",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=130,
        help="Players per week counted as roster-caliber (default 130 = 10 teams x 13).",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_METHOD,
        help=f"Method the others are compared against (default: {DEFAULT_METHOD}).",
    )
    parser.add_argument(
        "--out-streak",
        type=int,
        default=OUT_STREAK,
        help=f"Straight missed team games before the run day that mark a player known out "
        f"(default {OUT_STREAK}).",
    )
    parser.add_argument(
        "--protocol",
        default="daily",
        choices=["daily", "weekly"],
        help="daily: run every day, predicting the rest of the week (matches running the "
        "optimizer daily). weekly: Mondays only.",
    )
    parser.add_argument(
        "--no-vegas", action="store_true", help="Skip fetching/using Vegas lines."
    )
    parser.add_argument(
        "--oracle-teammates",
        action="store_true",
        help="DIAGNOSTIC (uses hindsight): apply teammate-out boosts only to games the "
        "teammate actually missed, to separate model error from absence-length error.",
    )
    return parser.parse_args()


def _merge(into: dict, other: dict) -> None:
    for sl, by_name in other.items():
        for name, a in by_name.items():
            b = into[sl][name]
            b[0] += a[0]
            b[1] += a[1]
            b[2] += a[2]


def _mae_bias(a: list) -> tuple[float, float]:
    return (a[0] / a[2], a[1] / a[2]) if a[2] else (math.nan, math.nan)


def main() -> None:
    args = parse_args()
    system = get_scoring_system(args.scoring)
    methods = [get_method(n) for n in dict.fromkeys([*args.methods, args.baseline, *args.adjust])]
    daily = args.protocol == "daily"

    totals: dict = defaultdict(lambda: defaultdict(_acc))
    games: dict = defaultdict(lambda: defaultdict(_acc))
    season_totals: dict[str, dict] = {}
    rank_corr: dict[str, list[float]] = defaultdict(list)
    top_streamers: dict[str, list[float]] = defaultdict(list)
    week_abs: dict = defaultdict(lambda: defaultdict(float))
    week_abs_next: dict = defaultdict(lambda: defaultdict(float))
    week_counts: dict[tuple, int] = defaultdict(int)
    n_weeks = 0

    print(f"Scoring: {system.name} ({system.description})")
    print(f"Protocol: {args.protocol} "
          f"({'a run every day, predicting the rest of the week' if daily else 'Mondays only'})")
    positions = load_positions()
    for season in args.seasons:
        try:
            box = load_season_box_scores(season)
        except Exception as exc:
            print(f"{season}: skipped ({type(exc).__name__}: {exc})")
            continue
        lines: dict = {}
        if not args.no_vegas:
            try:
                dates = sorted({d.date() for d in box["GAME_DATE"]})
                lines = team_lines(load_vegas_lines(season, dates))
            except Exception as exc:
                print(f"{season}: no Vegas lines ({type(exc).__name__}: {exc})")
        logs = build_game_logs(box, system, lines)
        try:
            prior_logs = build_game_logs(load_season_box_scores(previous_season(season)), system)
        except Exception as exc:
            print(f"{season}: no previous season ({exc}); prior-based methods use league rate")
            prior_logs = {}
        res = collect_season(
            logs, prior_logs, methods, args.adjust, args.pool_size,
            build_team_index(box), positions,
            args.out_streak, args.oracle_teammates, daily,
        )
        print(f"{season}: {len(logs)} players, {res.weeks} weeks", flush=True)
        n_weeks += res.weeks
        _merge(totals, res.totals)
        _merge(games, res.games)
        season_totals[season] = res.totals["all"]
        for name in res.week_abs:
            for wk, v in res.week_abs[name].items():
                week_abs[name][(season, wk)] += v
            for wk, v in res.week_abs_next[name].items():
                week_abs_next[name][(season, wk)] += v
        for wk, n in res.week_n.items():
            week_counts[(season, wk)] += n
        for name, vals in res.rank_corr.items():
            rank_corr[name].extend(vals)
        for name, vals in res.top_streamers.items():
            top_streamers[name].extend(vals)

    overall = totals["all"]
    if not overall:
        raise SystemExit("Nothing to backtest.")
    base = args.baseline
    print(f"\nPlayer-run samples: {overall[base][2]} ({n_weeks} weeks"
          f"{', 7 run days each' if daily else ''})\n")

    rng = np.random.default_rng(0)
    boot = paired_bootstrap(week_abs, week_counts, base, rng)
    boot_next = paired_bootstrap(week_abs_next, week_counts, base, rng)
    rows = sorted(((name, *_mae_bias(a)) for name, a in overall.items()), key=lambda r: r[1])
    w = max(len(r[0]) for r in rows)
    base_top = _mean(top_streamers[base])

    def vs(b: dict, name: str) -> str:
        if name == base:
            return "(baseline)"
        d, lo, hi = b[name]
        sig = "*" if (lo > 0 or hi < 0) else " "
        return f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]{sig}"

    print("Rest-of-week = error in each player's total over his remaining games that week")
    print("  (drives add/drop). Next game = error on his very next game (drives start/sit).")
    print(f"vs baseline = MAE difference from '{base}' with 95% CI; * = CI excludes 0")
    print(f"top-10 = actual pts/game of the method's top {TOP_STREAMERS} streaming-pool picks per "
          f"run, vs baseline ({base_top:.2f}); higher is better. Sorted by rest-of-week MAE.")
    print(f"  {'method':<{w}} {'rest-of-week':>12} {'bias':>6} {'vs baseline':>26}"
          f" {'next game':>10} {'vs baseline':>26} {'rank':>6} {'top-10':>7}")
    for name, mae, bias in rows:
        nmae, _ = _mae_bias(games["next game"][name])
        top = _mean(top_streamers[name]) - base_top
        print(f"  {name:<{w}} {mae:12.2f} {bias:+6.2f} {vs(boot, name):>26}"
              f" {nmae:10.2f} {vs(boot_next, name):>26} {_mean(rank_corr[name]):6.3f} {top:+7.2f}")

    best_new = next((r[0] for r in rows if r[0] != base), base)
    adjusted_opp = [f"{m} +opp" for m in args.adjust]
    best_tm = next((r[0] for r in rows if "+opp+tm" in r[0]), None)
    best_vegas = next((r[0] for r in rows if "+vegas" in r[0]), None)
    highlight = list(dict.fromkeys(
        n for n in ["season avg", base, *adjusted_opp, best_new, best_tm, best_vegas]
        if n in overall
    ))

    def table(source: dict, slices: tuple, title: str, unit: str) -> None:
        counts = ", ".join(f"{sl}: {source[sl][base][2]}" for sl in slices)
        print(f"\n{title} ({unit} MAE / bias)  [{counts}]")
        print(f"  {'method':<{w}}" + "".join(f"{s:>18}" for s in slices))
        for name in highlight:
            cells = []
            for sl in slices:
                mae, bias = _mae_bias(source[sl][name])
                cells.append(f"{mae:10.2f} / {bias:+5.2f}" if not math.isnan(mae) else f"{'-':>18}")
            print(f"  {name:<{w}}" + "".join(cells))

    table(games, tuple(b for _, _, b in HORIZON_BUCKETS), "Single games by days ahead", "per-game")
    if daily:
        table(totals, tuple(f"run {d}" for d in WEEKDAYS), "By run day", "rest-of-week")
    table(totals, ("roster-caliber", "streaming pool"), "By player group", "rest-of-week")
    table(totals, tuple(b for _, _, b in EXPERIENCE_BUCKETS),
          "By games played before the run", "rest-of-week")
    table(totals, ("teammate out", "no teammate out"),
          f"By whether a teammate was known out (>= {FRESH_ABSENCE_MINUTES:g} unabsorbed min)",
          "rest-of-week")
    if len(season_totals) > 1:
        print("\nRest-of-week MAE by season (is the winner stable?)")
        print(f"  {'method':<{w}}" + "".join(f"{s:>9}" for s in season_totals))
        for name in highlight:
            print(f"  {name:<{w}}" + "".join(
                f"{_mae_bias(t[name])[0]:9.2f}" for t in season_totals.values()))


if __name__ == "__main__":
    main()
