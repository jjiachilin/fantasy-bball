"""Live LightGBM predictions for optimize_lineup.py.

Builds the same features gbm_model.py trains on, from the same source (NBA.com box
scores via nba_api), with the same code (gbm_model.run_features / game_features), so
the live model sees inputs like the ones it was trained on. Train and save the model
first with:

    python gbm_model.py --save-live

Differences from training, all of which the model already handles as "missing":
- Vegas lines are not fetched live (they'd need lines for every past game this season
  to compute the player's usual implied total), so line features are NaN, as they are
  in training for games more than a day ahead.
- Box scores only include finished games, so "before the run day" means before today.

The model predicts ESPN-standard fantasy points. For leagues with custom scoring, each
player's predictions are scaled by (his ESPN points per game in your league) / (his
ESPN-standard points per game from box scores) this season.
"""

from datetime import date
import json
import math

import lightgbm as lgb
import pandas as pd
import requests

from backtest import (
    CACHE_DIR,
    ESPN_SCOREBOARD,
    MIN_PRIOR_GAMES,
    build_game_logs,
    build_team_index,
    league_rate,
    load_positions,
    load_season_box_scores,
    previous_season,
)
from fantasy_points import DEFAULT_SYSTEM, get_scoring_system
from fetcher import extract_positions, normalize_name, normalize_team
from gbm_model import live_model_path, game_features, run_day_state, run_features, team_game_days
from scoring import Game, GameLog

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
    """This season's player-games so far, refetched at most once a day."""
    cache = CACHE_DIR / f"live_player_games_{season}.csv"
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["GAME_DATE"])
        if date.fromtimestamp(cache.stat().st_mtime) == today:
            return df
    from nba_api.stats.endpoints import leaguegamelog

    df = leaguegamelog.LeagueGameLog(
        season=season,
        player_or_team_abbreviation="P",
        season_type_all_star="Regular Season",
        timeout=60,
    ).get_data_frames()[0]
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_csv(cache, index=False)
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


class LiveGBM:
    """Per-game LightGBM predictions for ESPN players over the matchup window."""

    def __init__(self, espn_year: int, today: date | None = None, scoring: str = DEFAULT_SYSTEM):
        path = live_model_path(scoring)
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found; train it with `python gbm_model.py --save-live`."
            )
        self.model = lgb.Booster(model_file=str(path))
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.mode = meta.get("mode", "direct")
        self.features = self.model.feature_name()

        self.today = today or date.today()
        self.run = self.today.toordinal()
        season = nba_season(espn_year)
        system = get_scoring_system(scoring)
        box = load_current_box_scores(season, self.today)
        box = box[box["GAME_DATE"].dt.date < self.today]
        try:
            prev_box = load_season_box_scores(previous_season(season))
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

    def predict(
        self, raw_players: list, espn_logs: dict[int, GameLog], dates: list[date]
    ) -> dict[int, dict[date, float]]:
        """ESPN player id -> {date: predicted fantasy points} for each game in `dates`.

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
                keys.append((espn_id, d, feats["baseline_pg"] * factor))

            espn_log = espn_logs.get(espn_id) or []
            if espn_log:
                scale_inputs[espn_id] = (
                    len(espn_log), sum(g.points for g in espn_log) / len(espn_log),
                    sum(g.points for g in prior) / len(prior),
                )

        if not rows:
            return {}
        frame = pd.DataFrame(rows)
        for col in self.features:
            if col not in frame:
                frame[col] = math.nan
        preds = self.model.predict(frame[self.features].astype(float))

        scales = self._league_scales(scale_inputs)
        out: dict[int, dict[date, float]] = {}
        for (espn_id, d, baseline), p in zip(keys, preds):
            value = float(p + baseline if self.mode == "residual" else p)
            out.setdefault(espn_id, {})[d] = round(max(value, 0.0) * scales.get(espn_id, 1.0), 2)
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
