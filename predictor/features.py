"""The daily evaluation rows every prediction method is scored on, and the features the
learned methods (LightGBM, transformer) use.

Every run day (each day of every Monday-Sunday week, or Mondays only with daily=False),
each player with >= MIN_PRIOR_GAMES earlier games this season gets one row per game he
plays from the run day through Sunday. Features use only games before the run day (plus
last season), and Vegas lines only 0-1 days ahead. The target is that game's fantasy
points; a rest-of-week prediction is the sum over the player-run's rows.

The same walk over run days (iter_run_days) builds the feature rows and the hand-built
formulas' predictions, so every method is evaluated on identical samples.
"""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from predictor.formulas import (
    TEAMMATES_OUT_MODELS,
    VEGAS_MODELS,
    Context,
    Game,
    GameAdjustments,
    GameLog,
    TeammatesOutModel,
    fit_game_adjustments,
    get_method,
    projected_minutes,
)
from sources.fantasy_points import DEFAULT_SYSTEM, get_scoring_system
from sources.game_logs import (
    MIN_PRIOR_GAMES,
    TeamIndex,
    build_game_logs,
    build_team_index,
    league_rate,
    team_game_days,
    teammates_out_inputs,
    weekly_windows,
)
from sources.nba import (
    CACHE_DIR,
    load_positions,
    load_season_box_scores,
    load_vegas_lines,
    previous_season,
    seasons_between,
    team_lines,
)

BASELINE_METHOD = "ewma min h=5 prior=last season k=250"
BASELINE_LABEL = BASELINE_METHOD + " +opp"
TRAIN_START = "2015-16"
POOL_SIZE = 130
MISSED_WINDOW = 5  # recent team games checked for the player's absence
RAW_TEAMMATE_MODEL = TeammatesOutModel(beta=1.0, same_position=0.0)
EXPERIENCE_BUCKETS = [(5, 14, "5-14 games"), (15, 29, "15-29 games"), (30, 10**6, "30+ games")]
HORIZON_BUCKETS = [(0, 1, "0-1 days ahead"), (2, 3, "2-3 days ahead"), (4, 6, "4-6 days ahead")]
VEGAS_MAX_HORIZON = 1  # lines are posted about a day ahead; farther games get none

KEY_COLS = ["season", "week", "run", "pid", "day", "group", "bucket", "points", "baseline"]


def _last(values: list[float], n: int) -> float:
    tail = values[-n:]
    return sum(tail) / len(tail) if tail else math.nan


def _sd(values: list[float]) -> float:
    if len(values) < 2:
        return math.nan
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _ewma(values: list[float], half_life: float) -> float:
    n = len(values)
    w = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]
    return sum(a * b for a, b in zip(w, values)) / sum(w)


def player_features(prior, prev, start, team_missed, tm, base_pg, rate, position) -> dict:
    pts = [g.points for g in prior]
    mins = [float(g.minutes) for g in prior]
    prev_min = sum(float(g.minutes) for g in prev if g.minutes) if prev else 0.0
    vacated = extra = 0.0
    if tm:
        vacated = sum(a.minutes * (1 - a.absorbed) for a in tm[2])
        extra = RAW_TEAMMATE_MODEL.extra_minutes(*tm[:3])
    pos = position or ""
    return {
        "n_games": len(prior),
        "season_ppg": sum(pts) / len(pts),
        "season_mpg": sum(mins) / len(mins),
        "season_ppm": sum(pts) / sum(mins),
        "last3_ppg": _last(pts, 3),
        "last5_ppg": _last(pts, 5),
        "last10_ppg": _last(pts, 10),
        "last3_mpg": _last(mins, 3),
        "last5_mpg": _last(mins, 5),
        "last10_mpg": _last(mins, 10),
        "ewma5_mpg": _ewma(mins, 5),
        "ewma5_ppg": _ewma(pts, 5),
        "ewma10_ppg": _ewma(pts, 10),
        "sd_pts": _sd(pts),
        "sd_min": _sd(mins),
        "prev_ppm": sum(g.points for g in prev) / prev_min if prev_min else math.nan,
        "prev_mpg": prev_min / len(prev) if prev else math.nan,
        "prev_games": len(prev) if prev else 0,
        "days_since_game": start - prior[-1].day,
        "team_games_missed": team_missed,
        "tm_vacated_min": vacated,
        "tm_extra_min": extra,
        "baseline_pg": base_pg,
        "league_ppm": rate if rate is not None else math.nan,
        "is_g": "G" in pos,
        "is_f": "F" in pos,
        "is_c": "C" in pos,
    }

def run_day_state(logs, prior_logs, run, index, positions, prior_rate):
    """League-wide inputs for one run day, from games before it only."""
    before = {pid: [g for g in games if g.day < run] for pid, games in logs.items()}
    rate = league_rate(before.values())
    rate = rate if rate is not None else prior_rate
    adjustments = fit_game_adjustments(before.values())
    tm_inputs = teammates_out_inputs(before, run, index, positions)
    return before, rate, adjustments, tm_inputs


def run_features(pid, prior, prev, run, team, team_days, rosters, tm, rate, position) -> dict:
    """Player features as of `run` (shared by training rows and live predictions)."""
    days = team_days[team]
    cut = bisect_left(days, run)
    recent = days[max(cut - MISSED_WINDOW, 0):cut]
    missed = sum(pid not in rosters[(team, d)] for d in recent)
    base_pg = get_method(BASELINE_METHOD)(prior, run, Context(prior_season=prev, league_rate=rate))
    return player_features(prior, prev, run, missed, tm, base_pg, rate, position)


def game_features(g, run, home, opp, usual_total) -> dict:
    """Features of one upcoming game. Vegas lines are hidden beyond VEGAS_MAX_HORIZON."""
    if g.day - run > VEGAS_MAX_HORIZON:
        g = g._replace(team_total=None, spread=None)
    return {
        "days_ahead": g.day - run,
        "b2b": g.b2b,
        "home": home,
        "opp_factor": opp,
        "team_total": g.team_total if g.team_total else math.nan,
        "team_total_rel": g.team_total / usual_total if g.team_total else math.nan,
        "spread": g.spread if g.spread is not None else math.nan,
    }


# --- The walk over run days -------------------------------------------------------------


@dataclass
class SeasonInputs:
    season: str
    logs: dict[int, GameLog]
    prior_logs: dict[int, GameLog]
    index: TeamIndex
    box: pd.DataFrame


def season_inputs(season: str, system, positions, fetch_vegas: bool) -> SeasonInputs:
    """Game logs (with Vegas lines if available) for a season and the one before.

    fetch_vegas=False only uses lines already cached in data/ (the feature rows were
    built that way); True fetches missing ones from ESPN.
    """
    box = load_season_box_scores(season)
    lines_cache = CACHE_DIR / f"vegas_lines_{season}.csv"
    lines: dict = {}
    if lines_cache.exists():
        lines = team_lines(pd.read_csv(lines_cache))
    elif fetch_vegas:
        try:
            lines = team_lines(load_vegas_lines(season, sorted({d.date() for d in box["GAME_DATE"]})))
        except Exception as exc:
            print(f"{season}: no Vegas lines ({type(exc).__name__}: {exc})")
    logs = build_game_logs(box, system, lines)
    try:
        prior_logs = build_game_logs(load_season_box_scores(previous_season(season)), system)
    except Exception:
        prior_logs = {}
    return SeasonInputs(season, logs, prior_logs, build_team_index(box), box)


class RunDay(NamedTuple):
    week: int
    run: int
    end: int  # Sunday
    before: dict[int, GameLog]
    rate: float | None
    adjustments: GameAdjustments
    tm_inputs: dict
    # (pid, games before the run day, games from the run day through Sunday), sorted by
    # average so far, best first (the order defines the roster-caliber / streaming split).
    players: list[tuple[int, GameLog, GameLog]]


def iter_run_days(inp: SeasonInputs, positions: dict[int, str], daily: bool):
    prior_rate = league_rate(inp.prior_logs.values())
    for week_idx, (start, end) in enumerate(weekly_windows(inp.logs)):
        for run in range(start, end + 1) if daily else [start]:
            before, rate, adjustments, tm_inputs = run_day_state(
                inp.logs, inp.prior_logs, run, inp.index, positions, prior_rate
            )
            week = []
            for pid, games in inp.logs.items():
                prior = before[pid]
                target = [g for g in games if run <= g.day <= end]
                if len(prior) >= MIN_PRIOR_GAMES and target:
                    week.append((sum(g.points for g in prior) / len(prior), pid, prior, target))
            week.sort(key=lambda w: w[0], reverse=True)
            yield RunDay(week_idx, run, end, before, rate, adjustments, tm_inputs,
                         [(pid, prior, target) for _, pid, prior, target in week])


def build_season_rows(season: str, system, positions: dict[int, str], daily: bool) -> list[dict]:
    inp = season_inputs(season, system, positions, fetch_vegas=False)
    box = inp.box
    rosters, team_of = inp.index
    home = {
        (int(p), d.date().toordinal()): "vs." in m
        for p, d, m in zip(box["PLAYER_ID"], box["GAME_DATE"], box["MATCHUP"])
    }
    team_days = team_game_days(rosters)
    rows = []
    for rd in iter_run_days(inp, positions, daily):
        for rank, (pid, prior, target) in enumerate(rd.players):
            feats = run_features(
                pid, prior, inp.prior_logs.get(pid), rd.run, team_of[(pid, prior[-1].day)],
                team_days, rosters, rd.tm_inputs.get(pid), rd.rate, positions.get(pid),
            )
            totals = [g.team_total for g in prior if g.team_total]
            usual_total = sum(totals) / len(totals) if totals else math.nan
            group = "roster-caliber" if rank < POOL_SIZE else "streaming pool"
            bucket = next(b for lo, hi, b in EXPERIENCE_BUCKETS if lo <= len(prior) <= hi)
            for g in target:
                opp = rd.adjustments.factor(g, True, False)
                rows.append({
                    "season": season, "week": rd.week, "run": rd.run, "pid": pid, "day": g.day,
                    "group": group, "bucket": bucket, "points": g.points,
                    "baseline": feats["baseline_pg"] * opp,
                    **feats,
                    "week_of_season": rd.week,
                    **game_features(g, rd.run, home.get((pid, g.day), False), opp, usual_total),
                })
    return rows


def load_dataset(seasons: list[str], scoring: str, rebuild: bool, daily: bool) -> pd.DataFrame:
    cache = CACHE_DIR / f"gbm_rows_{scoring}_{'daily' if daily else 'weekly'}.pkl"
    if cache.exists() and not rebuild:
        df = pd.read_pickle(cache)
        if set(seasons) <= set(df["season"]):
            return df[df["season"].isin(seasons)]
    system = get_scoring_system(scoring)
    positions = load_positions()
    rows = []
    for s in seasons:
        season_rows = build_season_rows(s, system, positions, daily)
        print(f"  {s}: {len(season_rows)} rows", flush=True)
        rows.extend(season_rows)
    df = pd.DataFrame(rows)
    df.to_pickle(cache)
    return df


# --- Hand-built formula predictions on the same rows ------------------------------------

# Per-game multipliers the formula variants can apply (see formulas.FormulaPredictor).
FACTOR_COLUMNS = (["opp", "b2b", "opp+b2b"] + [m.label for m in TEAMMATES_OUT_MODELS]
                  + [m.label for m in VEGAS_MODELS])


def _vegas_visible(g: Game, run: int) -> Game:
    if g.day - run <= VEGAS_MAX_HORIZON:
        return g
    return g._replace(team_total=None, spread=None)


def formula_frame(inp: SeasonInputs, positions, daily: bool, bases: list[str],
                  factors: bool) -> pd.DataFrame:
    """Per-game predictions of each base formula (and, if `factors`, every adjustment
    multiplier), indexed by (run, pid, day)."""
    methods = [get_method(b) for b in bases]
    keys, cols = [], defaultdict(list)
    for rd in iter_run_days(inp, positions, daily):
        adj = rd.adjustments
        for pid, prior, target in rd.players:
            ctx = Context(prior_season=inp.prior_logs.get(pid), league_rate=rd.rate)
            per_game = [m(prior, rd.run, ctx) for m in methods]
            if factors:
                tm = rd.tm_inputs.get(pid)
                tm_f = [m.factor(*tm[:3]) if tm else 1.0 for m in TEAMMATES_OUT_MODELS]
                proj_min = projected_minutes(prior)
            for g in target:
                keys.append((rd.run, pid, g.day))
                for b, v in zip(bases, per_game):
                    cols[b].append(v)
                if not factors:
                    continue
                cols["opp"].append(adj.factor(g, True, False))
                cols["b2b"].append(adj.factor(g, False, True))
                cols["opp+b2b"].append(adj.factor(g, True, True))
                for m, f in zip(TEAMMATES_OUT_MODELS, tm_f):
                    cols[m.label].append(f)
                visible = _vegas_visible(g, rd.run)
                for vm in VEGAS_MODELS:
                    cols[vm.label].append(vm.factor(visible, prior, proj_min))
    index = pd.MultiIndex.from_tuples(keys, names=["run", "pid", "day"])
    return pd.DataFrame(dict(cols), index=index)


# --- Dataset ----------------------------------------------------------------------------


class Dataset:
    """The daily rows for TRAIN_START..last_season, plus on-demand formula predictions.

    Every method's predictions are aligned with `season_rows(season)`.
    """

    def __init__(self, last_season: str, scoring: str = DEFAULT_SYSTEM, daily: bool = True,
                 rebuild: bool = False, vegas: bool = True, first: str = TRAIN_START):
        self.seasons = seasons_between(first, last_season)
        self.scoring, self.system = scoring, get_scoring_system(scoring)
        self.daily, self.vegas = daily, vegas
        print(f"Loading daily rows for {self.seasons[0]}..{self.seasons[-1]} "
              "(cached in data/ after the first build)", flush=True)
        self.rows = load_dataset(self.seasons, scoring, rebuild, daily).reset_index(drop=True)
        self._positions = None
        self._formulas: dict[str, pd.DataFrame] = {}

    @property
    def positions(self) -> dict[int, str]:
        if self._positions is None:
            self._positions = load_positions()
        return self._positions

    def season_mask(self, season: str) -> np.ndarray:
        return (self.rows["season"] == season).to_numpy()

    def season_rows(self, season: str) -> pd.DataFrame:
        return self.rows[self.season_mask(season)]

    def formula_columns(self, season: str, bases: list[str]) -> pd.DataFrame:
        """Base-formula predictions and adjustment factors aligned with season_rows(season).

        Computed in one walk over the season for every base not computed yet, so ask for
        all the bases you need at once.
        """
        have = self._formulas.get(season)
        missing = [b for b in dict.fromkeys(bases) if have is None or b not in have]
        if missing or have is None:
            print(f"  {season}: computing {len(missing)} formula method(s)", flush=True)
            inp = season_inputs(season, self.system, self.positions, fetch_vegas=self.vegas)
            new = formula_frame(inp, self.positions, self.daily, missing, factors=have is None)
            rows = self.season_rows(season)
            idx = pd.MultiIndex.from_arrays([rows["run"], rows["pid"], rows["day"]])
            new = new.reindex(idx)
            if new.isna().any().any():
                raise ValueError(f"{season}: formula walk and cached rows disagree; "
                                 "rebuild the rows with --rebuild")
            new.index = rows.index
            have = new if have is None else pd.concat([have, new], axis=1)
            self._formulas[season] = have
        return have
