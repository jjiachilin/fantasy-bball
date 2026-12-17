"""Live inputs for the learned predictors (predictor/lgbm.py LiveGBM, predictor/transformer.py
LiveTransformer) in optimize_lineup.py.

Builds the same per-game feature rows the models train on, from the same source (NBA.com
box scores via nba_api), with the same code (predictor.features.run_features /
game_features), so the live models see inputs like the ones they were trained on.

Differences from training, all of which the models already handle as "missing":
- Vegas lines are not fetched live (they'd need lines for every past game this season
  to compute the player's usual implied total), so line features are NaN, as they are
  in training for games more than a day ahead.
- Box scores only include finished games, so "before the run day" means before today.

The models predict ESPN-standard fantasy points. For leagues with custom scoring, each
player's predictions are scaled by (his ESPN points per game in your league) / (his
ESPN-standard points per game from box scores) this season.
"""

from datetime import date, timedelta
import math

import pandas as pd
import requests

from predictor.features import game_features, run_day_state, run_features
from predictor.formulas import Game, GameLog
from sources.espn import extract_positions, normalize_name, normalize_team
from sources.fantasy_points import DEFAULT_SYSTEM, get_scoring_system
from sources.game_logs import (
    MIN_PRIOR_GAMES,
    build_game_logs,
    build_team_index,
    league_rate,
    team_game_days,
)
from sources.nba import (CACHE_DIR, ESPN_SCOREBOARD, _with_retries, load_positions,
                         load_season_box_scores, previous_season)

NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
MIN_SCALE_GAMES = 5  # games needed to trust a player's own league-scoring ratio
SCALE_RANGE = (0.5, 2.0)


def nba_season(espn_year: int) -> str:
    """ESPN's season year (e.g. 2027) -> NBA.com season string ("2026-27")."""
    return f"{espn_year - 1}-{str(espn_year)[-2:]}"


def _strip_suffix(name: str) -> str:
    parts = name.split()
    return " ".join(parts[:-1]) if len(parts) > 1 and parts[-1] in NAME_SUFFIXES else name


def load_current_box_scores(season: str, today: date) -> pd.DataFrame:
    """This season's player-games so far. The cache is updated incrementally (only the
    games since the last cached game date) since a full-season refetch from
    stats.nba.com is slow and flaky."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"live_player_games_{season}.csv"
    existing = None
    if cache.exists():
        existing = pd.read_csv(cache, parse_dates=["GAME_DATE"])
        if not existing.empty:  # a header-only cache (no games) counts as missing
            if existing["GAME_DATE"].max().date() >= today:
                return existing
        else:
            existing = None

    def fetch() -> pd.DataFrame:
        from nba_api.stats.endpoints import leaguegamelog

        kwargs = dict(
            season=season,
            player_or_team_abbreviation="P",
            season_type_all_star="Regular Season",
            timeout=50,
        )
        if existing is not None and not existing.empty:
            since = existing["GAME_DATE"].max().date() + timedelta(days=1)
            kwargs["date_from_nullable"] = since.strftime("%m/%d/%Y")
        df = leaguegamelog.LeagueGameLog(**kwargs).get_data_frames()[0]
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        if not len(df):  # keep GAME_DATE datetime-typed even when empty
            df["GAME_DATE"] = pd.Series(dtype="datetime64[ns]")
        return df

    try:
        df = _with_retries(fetch, attempts=1, backoff=3.0)
    except Exception as exc:  # noqa: BLE001 - a stale cache is better than no predictor
        if existing is not None and not existing.empty:
            print(f"Warning: refetch of {season} box scores failed ({exc}); "
                  f"using the stale cache (through {existing['GAME_DATE'].max().date()}).")
            return existing
        raise
    if len(df):
        if existing is not None and not existing.empty:
            df = pd.concat([existing, df], ignore_index=True)
            df = df.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"])
        df = df.sort_values(["GAME_DATE", "PLAYER_NAME"]).reset_index(drop=True)
        df.to_csv(cache, index=False)
    elif existing is not None and not existing.empty:
        return existing  # no new games: keep the existing cache intact
    return df


def fetch_matchups(dates: list[date]) -> dict[tuple[str, int], tuple[str, bool]]:
    """(team, day ordinal) -> (opponent, is home) from ESPN's NBA scoreboard."""
    out: dict[tuple[str, int], tuple[str, bool]] = {}
    for d in dates:
        resp = requests.get(ESPN_SCOREBOARD, params={"dates": d.strftime("%Y%m%d")}, timeout=10)
        resp.raise_for_status()
        for event in resp.json().get("events", []):
            for comp in event.get("competitions", []):
                teams = {
                    c.get("homeAway"): normalize_team(c.get("team", {}).get("abbreviation"))
                    for c in comp.get("competitors", [])
                }
                if "home" in teams and "away" in teams:
                    out[(teams["home"], d.toordinal())] = (teams["away"], True)
                    out[(teams["away"], d.toordinal())] = (teams["home"], False)
    return out


def _position_string(espn_positions: tuple[str, ...]) -> str:
    """ESPN positions -> NBA.com style ("G-F"), used when NBA.com has no position."""
    groups = [("G", {"PG", "SG"}), ("F", {"SF", "PF"}), ("C", {"C"})]
    return "-".join(g for g, slots in groups if slots & set(espn_positions))


class LiveFeatures:
    """Run-day state and per-game feature rows for ESPN players (shared by LiveGBM and
    LiveTransformer)."""

    def __init__(self, espn_year: int, today: date | None = None, scoring: str = DEFAULT_SYSTEM):
        self.today = today or date.today()
        self.run = self.today.toordinal()
        self.season = nba_season(espn_year)
        system = get_scoring_system(scoring)
        box = load_current_box_scores(self.season, self.today)
        if len(box):  # an empty box frame can have an object-typed GAME_DATE
            box = box[pd.to_datetime(box["GAME_DATE"]).dt.date < self.today]
        self.box = box
        try:
            prev_box = load_season_box_scores(previous_season(self.season))
        except Exception:
            prev_box = box.iloc[0:0]

        self.logs = build_game_logs(box, system)
        self.prior_logs = build_game_logs(prev_box, system) if len(prev_box) else {}
        self.index = build_team_index(box)
        self.team_days = team_game_days(self.index[0])
        self.positions = load_positions()
        self.before, self.rate, self.adjustments, self.tm_inputs = run_day_state(
            self.logs, self.prior_logs, self.run, self.index, self.positions,
            league_rate(self.prior_logs.values()),
        )

        # Name -> NBA.com id; this season's players win collisions with last season's.
        self.ids: dict[str, int] = {}
        for df in (prev_box, box):
            for pid, name in zip(df["PLAYER_ID"], df["PLAYER_NAME"]):
                norm = normalize_name(str(name))
                self.ids[norm] = int(pid)
                self.ids.setdefault(_strip_suffix(norm), int(pid))

    def nba_id(self, name: str) -> int | None:
        norm = normalize_name(name)
        return self.ids.get(norm) or self.ids.get(_strip_suffix(norm))

    def build_rows(self, raw_players: list, espn_logs: dict[int, GameLog], dates: list[date]):
        """(feature rows, keys, league-scale inputs) for each upcoming game in `dates`.

        keys[i] = dict(espn_id, date, pid, day, opp, home, b2b, baseline) for rows[i].
        Players that can't be matched to NBA.com or have fewer than MIN_PRIOR_GAMES
        games this season are left out, so callers fall back to the hand-built method.
        """
        upcoming = fetch_matchups(sorted({self.today, *dates}))
        played = set(self.index[0])  # (team, day) of finished games
        rows, keys, scale_inputs = [], [], {}
        rosters, team_of = self.index

        for raw in raw_players:
            espn_id = int(raw.playerId)
            pid = self.nba_id(str(raw.name))
            prior = self.before.get(pid) if pid is not None else None
            if not prior or len(prior) < MIN_PRIOR_GAMES:
                continue
            prev = self.prior_logs.get(pid)
            position = self.positions.get(pid) or _position_string(extract_positions(raw))
            feats = run_features(
                pid, prior, prev, self.run, team_of[(pid, prior[-1].day)], self.team_days,
                rosters, self.tm_inputs.get(pid), self.rate, position,
            )
            team = normalize_team(getattr(raw, "proTeam", ""))
            for d in dates:
                day = d.toordinal()
                if (team, day) not in upcoming:
                    continue
                opp, home = upcoming[(team, day)]
                b2b = (team, day - 1) in played or (team, day - 1) in upcoming
                game = Game(day, 0.0, opponent=opp, b2b=b2b)
                factor = self.adjustments.factor(game, True, False)
                rows.append({**feats, **game_features(game, self.run, home, factor, math.nan)})
                keys.append({"espn_id": espn_id, "date": d, "pid": pid, "day": day, "opp": opp,
                             "home": home, "b2b": b2b, "baseline": feats["baseline_pg"] * factor})

            espn_log = espn_logs.get(espn_id) or []
            if espn_log:
                scale_inputs[espn_id] = (
                    len(espn_log), sum(g.points for g in espn_log) / len(espn_log),
                    sum(g.points for g in prior) / len(prior),
                )
        return rows, keys, scale_inputs

    def finish(self, keys: list[dict], values, scale_inputs) -> dict[int, dict[date, float]]:
        """ESPN id -> {date: points}, clipped at 0 and scaled to the league's scoring."""
        scales = self._league_scales(scale_inputs)
        out: dict[int, dict[date, float]] = {}
        for key, value in zip(keys, values):
            scaled = max(float(value), 0.0) * scales.get(key["espn_id"], 1.0)
            out.setdefault(key["espn_id"], {})[key["date"]] = round(scaled, 2)
        return out

    @staticmethod
    def _league_scales(inputs: dict[int, tuple[int, float, float]]) -> dict[int, float]:
        """Per-player (league points / ESPN-standard points), or the pool-wide ratio for
        players with few games. ~1.0 everywhere in an ESPN-standard league."""
        lo, hi = SCALE_RANGE
        num = sum(n * league for n, league, _ in inputs.values())
        den = sum(n * std for n, _, std in inputs.values())
        pooled = min(max(num / den, lo), hi) if den > 0 else 1.0
        scales = {}
        for espn_id, (n, league, std) in inputs.items():
            if n >= MIN_SCALE_GAMES and std > 0:
                scales[espn_id] = min(max(league / std, lo), hi)
            else:
                scales[espn_id] = pooled
        return scales
