"""Transformer player encoder for per-game fantasy points.

A causal transformer reads a player's raw game history (box-score tokens); a head
turns its summary plus facts about an upcoming game into a points prediction.
Optional encoders add the current rotation (attention over teammates) and the matchup
(attention over the opponent's recent games).

Training a model = two steps, both using only seasons before the one it predicts:
  1. Pretraining (next-game prediction) on every career game log from 1996-97 up to
     the last allowed season: each position of the causal encoder predicts the
     player's next game. Needs box scores only. Cached per last season and seed.
  2. Fine-tuning on the daily rows (predictor/features.py, 2015-16 up to the last allowed
     season): for each player on each run day, the encoder reads his last SEQ_LEN games
     before the run day and the head predicts each remaining game through Sunday from
     the encoder output plus game facts (days ahead, home, back-to-back, opponent
     factor, Vegas lines 0-1 days ahead, teammates out, ...). Cached per design, last
     season and seed in data/checkpoints/.

Evaluate with evaluation/backtest.py. The method name picks the design; the default
"transformer" is the live design (direct target, rotation + matchup encoders, 4 epochs,
seed 0). Options after the name, space-separated:
  residual | direct     predict a correction to the best formula, or points (default)
  -rotation -matchup    drop an encoder;  plain = both dropped
  tm-positions          rotation encoder also sees teammates' positions
  minutes=aux|factor    also predict minutes (extra loss), or points = minutes x rate
  minutes=budget        like factor, but minutes are a softmax share of the team's ~240
                        among the player and his run-day teammates (needs the rotation
                        encoder), so an absent teammate's minutes go to the others
  pretrain-minutes      also predict minutes in pretraining
  no-pretrain           skip pretraining
  epochs=N seeds=0,1 lr=X d=N encoder-lr=X max-groups=N
  monitor               log validation metrics on the test season after every epoch
                        (dev runs only; plot with training/plot_training.py)

    python -m evaluation.backtest --seasons 2022-23 --methods transformer "transformer tm-positions"
    python -m training.train_live --method transformer       # for optimize_lineup.py
"""

from datetime import date
import math
import time
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

# Device for training/inference. Defaults to CPU; toggle per run with set_device(...) --
# driven by the CLI --device flag (cpu | auto | cuda). See set_device / get_device.
_DEVICE = torch.device("cpu")


def set_device(dev: str = "cpu") -> torch.device:
    """Select the training/inference device. Must be called before building/using a
    transformer model. "cpu" (default), "auto" (GPU when available, else CPU), or
    "cuda" (GPU required; errors if no CUDA/ROCm device is present)."""
    global _DEVICE
    dev = (dev or "cpu").lower().strip()
    if dev == "cpu":
        _DEVICE = torch.device("cpu")
    elif dev == "auto":
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif dev == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda: no GPU (CUDA/ROCm) available")
        _DEVICE = torch.device("cuda")
    else:
        raise ValueError(f"--device must be one of cpu, auto, cuda (got {dev!r})")
    return _DEVICE


def get_device() -> torch.device:
    """The device currently selected by set_device (defaults to CPU)."""
    return _DEVICE


def _t(arr) -> torch.Tensor:
    """numpy -> tensor on the current device (GPU only if set_device picked one)."""
    return torch.from_numpy(arr).to(_DEVICE)


from predictor.base import Predictor
from predictor.features import TRAIN_START
from predictor.formulas import GameLog
from predictor.live import LiveFeatures
from sources.fantasy_points import DEFAULT_SYSTEM, DOUBLE_DIGIT_STATS, get_scoring_system
from sources.nba import (CHECKPOINT_DIR, load_positions, load_season_box_scores,
                         previous_season, seasons_between)

PRETRAIN_START = "1996-97"
SEQ_LEN = 32

# Per-game token: box score (z-scored) + context flags.
BOX_STATS = ["MIN", "PTS", "REB", "OREB", "AST", "STL", "BLK", "TOV", "FGM", "FGA",
             "FG3M", "FG3A", "FTM", "FTA", "PF", "PLUS_MINUS"]
TOKEN_FLAGS = ["home", "win", "b2b", "new_season", "new_team", "log_gap"]
# Facts about the game being predicted, available in pretraining and fine-tuning.
BASIC_QUERY = ["q_log_gap", "q_home", "q_b2b", "q_new_season"]
# Extra facts about the target game and player, from gbm_model's daily rows.
ROW_QUERY = ["days_ahead", "opp_factor", "team_total_rel", "spread", "tm_extra_min",
             "tm_vacated_min", "team_games_missed", "n_games", "season_ppg", "season_mpg",
             "prev_ppm", "prev_mpg", "prev_games", "baseline_pg", "is_g", "is_f", "is_c",
             "days_since_game"]
MAX_GAP_DAYS = 60
# Rotation encoder (--rotation): the player's teammates as of the run day.
TEAM_WINDOW = 10  # team games (this season, before the run day) that define the roster
MAX_TEAMMATES = 16  # most-used teammates kept, by recent minutes
TM_FEATURES = ["last5_min", "last5_pts", "last10_min", "last10_pts", "last10_reb",
               "last10_ast", "played_last", "played_frac5", "missed_streak", "log_days_since"]
# --tm-positions: each teammate's NBA.com position, and whether it overlaps the player's.
TM_POSITION_FEATURES = ["is_g", "is_f", "is_c", "same_position"]
# Matchup encoder (--matchup): the opponent's recent games as of the run day.
OPP_WINDOW = 10  # opponent games (this season, before the run day)
OPP_FEATURES = ["fpts_allowed", "pts_allowed", "reb_allowed", "ast_allowed", "fg3m_allowed",
                "pace", "own_fpts", "win", "home", "log_days_before_run"]

N_HEADS, N_LAYERS = 4, 3
# No dropout in the encoder: ~1M training rows for ~140k weights, and on CPU the
# attention-dropout masks cost more than the rest of the training step.
ENCODER_DROPOUT, HEAD_DROPOUT = 0.0, 0.1
BATCH = 512
PRETRAIN_EPOCHS = 4
PRETRAIN_LR = 1e-3
FINETUNE_LR = 3e-4
DEV_EPOCHS = 5
WEIGHT_DECAY = 0.01
POINT_SCALE = 10.0  # fantasy points per unit of network output
# --minutes: weight of the minutes loss next to the points loss (both in units of 10).
MINUTES_WEIGHT = 0.5
MIN_COL = 1 + BOX_STATS.index("MIN")  # column of minutes in Tokens._stats / features
# minutes=budget: a teammate's prior claim on minutes = his recent minutes per game played x
# his share of the team's last 5 games (TM_FEATURES columns, minutes scaled by 1/36).
TEAM_MINUTES = 240.0
TM_MIN5, TM_PLAYED5 = TM_FEATURES.index("last5_min"), TM_FEATURES.index("played_frac5")


# --- Token table ------------------------------------------------------------------------


def fantasy_points(box: pd.DataFrame, system) -> np.ndarray:
    """Vectorized ScoringSystem.points over box-score rows."""
    total = sum(w * box[s].fillna(0).to_numpy(float) for s, w in system.weights.items())
    if system.bonuses:
        doubles = sum((box[s].fillna(0).to_numpy() >= 10).astype(int) for s in DOUBLE_DIGIT_STATS)
        total = total + system.bonuses.get("TD", 0.0) * (doubles >= 3)
        total = total + system.bonuses.get("DD", 0.0) * (doubles >= 2)
    return total


class Tokens:
    """Every player-game since PRETRAIN_START, sorted by (player, day)."""

    def __init__(self, last_season: str, system, box: pd.DataFrame | None = None):
        """Seasons PRETRAIN_START..last_season, or `box` (player-games with a "season"
        column) if given, as live_nn.py does."""
        if box is None:
            frames = []
            for s in seasons_between(PRETRAIN_START, last_season):
                b = load_season_box_scores(s)
                b["season"] = s
                frames.append(b)
            box = pd.concat(frames, ignore_index=True)
        box = box[pd.to_numeric(box["MIN"], errors="coerce").fillna(0) > 0].copy()
        box = box.reset_index(drop=True)
        box["day"] = box["GAME_DATE"].map(lambda d: d.date().toordinal())
        team_days = set(zip(box["TEAM_ABBREVIATION"], box["day"]))
        box["b2b"] = [(t, d - 1) in team_days for t, d in zip(box["TEAM_ABBREVIATION"], box["day"])]
        box["home"] = box["MATCHUP"].str.contains("vs.", regex=False)
        box["win"] = box["WL"] == "W"
        box["fpts"] = fantasy_points(box, system)
        box = box.sort_values(["PLAYER_ID", "day"]).reset_index(drop=True)

        pid = box["PLAYER_ID"].to_numpy()
        first = np.r_[True, pid[1:] != pid[:-1]]
        gap = np.r_[0, np.diff(box["day"].to_numpy())].astype(float)
        gap[first] = MAX_GAP_DAYS
        box["log_gap"] = np.log1p(np.clip(gap, 0, MAX_GAP_DAYS))
        season = box["season"].to_numpy()
        box["new_season"] = first | np.r_[True, season[1:] != season[:-1]]
        team = box["TEAM_ABBREVIATION"].to_numpy()
        box["new_team"] = ~first & np.r_[False, team[1:] != team[:-1]]

        self.pid = pid.astype(np.int64)
        self.day = box["day"].to_numpy(np.int64)
        self.season = season
        self.team = team
        self.opp = box["MATCHUP"].str.split().str[-1].to_numpy()
        self.win = box["win"].to_numpy(np.float32)
        self.points = box["fpts"].to_numpy(np.float32)
        self.home = box["home"].to_numpy(np.float32)
        self.b2b = box["b2b"].to_numpy(np.float32)
        self.new_season = box["new_season"].to_numpy(np.float32)
        self.log_gap = box["log_gap"].to_numpy(np.float32)
        self._stats = np.column_stack([box["fpts"].to_numpy(float)]
                                      + [box[c].fillna(0).to_numpy(float) for c in BOX_STATS])
        self._flags = box[TOKEN_FLAGS].to_numpy(float)
        self.key = self.pid * 1_000_000 + self.day
        self.features = None
        self.stat_mu = self.stat_sd = None
        print(f"  token table: {len(box)} player-games, {self._stats.shape[1] + len(TOKEN_FLAGS)}"
              " features per game")

    def normalize(self, last_season: str) -> None:
        """z-score box stats with statistics from PRETRAIN_START..last_season only."""
        fit = (self.season >= PRETRAIN_START) & (self.season <= last_season)
        self.set_normalization(self._stats[fit].mean(0), self._stats[fit].std(0) + 1e-6)

    def set_normalization(self, mu: np.ndarray, sd: np.ndarray) -> None:
        self.stat_mu, self.stat_sd = np.asarray(mu, float), np.asarray(sd, float)
        self.points_mean, self.points_sd = float(self.stat_mu[0]), float(self.stat_sd[0])
        self.features = np.column_stack(
            [(self._stats - self.stat_mu) / self.stat_sd, self._flags]
        ).astype(np.float32)

    def history_end(self, pid: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(first token of the player, one past his last token before `day`)."""
        start = np.searchsorted(self.key, pid.astype(np.int64) * 1_000_000)
        end = np.searchsorted(self.key, pid.astype(np.int64) * 1_000_000 + day.astype(np.int64))
        return start, end

    def gather(self, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Right-padded windows of the last SEQ_LEN tokens: (features B x L x F, lengths B)."""
        length = np.minimum(end - start, SEQ_LEN)
        idx = (end - length)[:, None] + np.arange(SEQ_LEN)[None, :]
        valid = np.arange(SEQ_LEN)[None, :] < length[:, None]
        x = self.features[np.where(valid, idx, 0)]
        x[~valid] = 0.0
        return x, length


# --- Model ------------------------------------------------------------------------------


class PlayerEncoder(nn.Module):
    """Causal transformer over a player's game tokens."""

    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)
        self.position = nn.Embedding(SEQ_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, N_HEADS, 2 * d_model, ENCODER_DROPOUT, batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        mask = torch.triu(torch.full((SEQ_LEN, SEQ_LEN), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B x L x F (right-padded) -> B x L x D; position t sees tokens <= t only."""
        h = self.embed(x) + self.position.weight[None, : x.shape[1]]
        return self.norm(self.layers(h, mask=self.causal_mask, is_causal=True))


class RotationEncoder(nn.Module):
    """Attention over the player's teammates; the player's encoder state is the query."""

    def __init__(self, d_model: int, n_features: int = len(TM_FEATURES)):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, d_model), nn.GELU(),
                                   nn.Linear(d_model, d_model))
        self.null = nn.Parameter(torch.zeros(1, 1, d_model))  # "no teammates" slot
        self.layer = nn.TransformerEncoderLayer(d_model, N_HEADS, 2 * d_model, 0.0,
                                                batch_first=True, norm_first=True)
        self.query = nn.Linear(d_model, d_model)
        self.attend = nn.MultiheadAttention(d_model, N_HEADS, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tm_x, tm_valid, player, slots: bool = False):
        """tm_x G x T x F, tm_valid G x T (bool), player G x D -> G x D (and, with
        `slots`, each teammate's state after self-attention, G x T x D)."""
        h = torch.cat([self.null.expand(len(tm_x), 1, -1), self.embed(tm_x)], 1)
        pad = ~torch.cat([torch.ones(len(tm_x), 1, dtype=torch.bool, device=tm_x.device), tm_valid], 1)
        h = self.layer(h, src_key_padding_mask=pad)
        out, _ = self.attend(self.query(player)[:, None], h, h, key_padding_mask=pad)
        return (self.norm(out[:, 0]), h[:, 1:]) if slots else self.norm(out[:, 0])


class Rotation:
    """Teammate sets per player-run, using only team games before the run day.

    One set per (season, team, run day), shared by that team's players; each player's
    own slot is masked out at batch time. `data` needs only per-group arrays `end`,
    `group_season`, `group_run` and `group_pid` (live_nn.py passes a namespace).
    With `positions`, each teammate also gets TM_POSITION_FEATURES; "same_position"
    depends on the player, so it is added at batch time.
    """

    def __init__(self, tokens: Tokens, data: "RowData", positions: bool = False):
        t0 = time.time()
        self.positions = positions
        self.n_features = len(TM_FEATURES) + (len(TM_POSITION_FEATURES) if positions else 0)
        pos_of = load_positions() if positions else {}

        def pos_flags(pids):
            """P x 3 (G, F, C); all zero if the position is unknown."""
            pos = [pos_of.get(int(p), "") for p in pids]
            return np.array([[c in q for c in "GFC"] for q in pos], np.float32).reshape(-1, 3)

        last_tok = data.end - 1
        g_team = tokens.team[last_tok]
        combos = pd.DataFrame({"season": data.group_season, "team": g_team, "run": data.group_run})
        uniq, self.combo_of_group = np.unique(
            combos["season"] + ":" + combos["team"] + ":" + combos["run"].astype(str),
            return_inverse=True,
        )
        team_games = pd.DataFrame({"season": tokens.season, "team": tokens.team,
                                   "day": tokens.day, "idx": np.arange(len(tokens.pid))})
        members = team_games.groupby(["season", "team", "day"])["idx"].apply(np.array).to_dict()
        team_days: dict[tuple, list] = {}
        for s, t, d in members:
            team_days.setdefault((s, t), []).append(d)
        for days in team_days.values():
            days.sort()

        stats = tokens._stats  # raw: fpts, then BOX_STATS
        col = {name: 1 + BOX_STATS.index(name) for name in ("MIN", "REB", "AST")}
        cums = {k: np.r_[0.0, np.cumsum(stats[:, c])] for k, c in
                [("pts", 0), ("min", col["MIN"]), ("reb", col["REB"]), ("ast", col["AST"])]}

        def last_mean(name, start, end, k):
            lo = np.maximum(end - k, start)
            return (cums[name][end] - cums[name][lo]) / np.maximum(end - lo, 1)

        n = len(uniq)
        self.x = np.zeros((n, MAX_TEAMMATES, self.n_features - positions), np.float32)
        self.pids = np.full((n, MAX_TEAMMATES), -1, np.int64)
        for i, combo in enumerate(uniq):
            s, t, run = combo.split(":")
            run = int(run)
            days = team_days.get((s, t), [])
            cut = int(np.searchsorted(days, run))
            recent = days[max(cut - TEAM_WINDOW, 0):cut][::-1]  # most recent first
            if not recent:
                continue
            played = [set(tokens.pid[members[(s, t, d)]]) for d in recent]
            pids = np.array(sorted(set().union(*played)), np.int64)
            start = np.searchsorted(tokens.key, pids * 1_000_000)
            end = np.searchsorted(tokens.key, pids * 1_000_000 + run)
            # Still on this team: his latest game before the run day was for it.
            keep = (end > start) & (tokens.team[end - 1] == t) & (tokens.season[end - 1] == s)
            pids, start, end = pids[keep], start[keep], end[keep]
            if not len(pids):
                continue
            m = np.array([[p in roster for roster in played] for p in pids])  # P x games
            streak = np.where(m.any(1), m.argmax(1), len(recent))
            feats = np.column_stack([
                last_mean("min", start, end, 5) / 36, last_mean("pts", start, end, 5) / 30,
                last_mean("min", start, end, 10) / 36, last_mean("pts", start, end, 10) / 30,
                last_mean("reb", start, end, 10) / 10, last_mean("ast", start, end, 10) / 10,
                m[:, 0], m[:, :5].mean(1), streak / TEAM_WINDOW,
                np.log1p(np.clip(run - tokens.day[end - 1], 0, MAX_GAP_DAYS)) / np.log1p(MAX_GAP_DAYS),
            ])
            if positions:
                feats = np.column_stack([feats, pos_flags(pids)])
            order = np.argsort(-feats[:, 2])[:MAX_TEAMMATES]
            self.x[i, : len(order)] = feats[order]
            self.pids[i, : len(order)] = pids[order]
        self.group_pid = data.group_pid
        if positions:
            self.group_pos = pos_flags(data.group_pid)
            known = self.group_pos.any(1).mean()
            print(f"  rotation: positions known for {known:.1%} of players", flush=True)
        print(f"  rotation: {n} team-run rosters ({time.time() - t0:.0f}s)", flush=True)

    def batch(self, groups: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.combo_of_group[groups]
        valid = (self.pids[c] >= 0) & (self.pids[c] != self.group_pid[groups][:, None])
        x = self.x[c]
        if self.positions:
            same = (x[..., -3:] * self.group_pos[groups][:, None, :]).max(-1, keepdims=True)
            x = np.concatenate([x, same], -1)
        return _t(x), _t(valid)


class MatchupEncoder(nn.Module):
    """Attention over the opponent's recent games; query = player state + game facts."""

    def __init__(self, d_model: int):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(len(OPP_FEATURES), d_model), nn.GELU(),
                                   nn.Linear(d_model, d_model))
        self.recency = nn.Embedding(OPP_WINDOW, d_model)
        self.null = nn.Parameter(torch.zeros(1, 1, d_model))  # "no opponent games" slot
        self.layer = nn.TransformerEncoderLayer(d_model, N_HEADS, 2 * d_model, 0.0,
                                                batch_first=True, norm_first=True)
        self.query = nn.Linear(d_model + len(BASIC_QUERY), d_model)
        self.attend = nn.MultiheadAttention(d_model, N_HEADS, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, op_x, op_valid, player, q_basic):
        """op_x R x K x F (most recent first), op_valid R x K, player R x D -> R x D."""
        h = self.embed(op_x) + self.recency.weight[None]
        h = torch.cat([self.null.expand(len(op_x), 1, -1), h], 1)
        pad = ~torch.cat([torch.ones(len(op_x), 1, dtype=torch.bool, device=op_x.device), op_valid], 1)
        h = self.layer(h, src_key_padding_mask=pad)
        q = self.query(torch.cat([player, q_basic], -1))[:, None]
        out, _ = self.attend(q, h, h, key_padding_mask=pad)
        return self.norm(out[:, 0])


class Matchup:
    """Opponent's last OPP_WINDOW games (this season, before the run day) per target row."""

    def __init__(self, tokens: Tokens, df: pd.DataFrame, opp: np.ndarray | None = None):
        """df: target rows (season, run, pid, day). opp: each row's opponent; by default
        taken from the player's box-score line for that game (live_nn.py passes the
        schedule's opponent, since the game hasn't been played)."""
        t0 = time.time()
        # Team-game table: each team's totals per game, and what its opponent scored.
        stats = tokens._stats
        c = {k: 1 + BOX_STATS.index(k) for k in ("PTS", "REB", "AST", "FG3M", "FGA", "FTA", "TOV", "OREB")}
        tg = pd.DataFrame({
            "season": tokens.season, "team": tokens.team, "opp": tokens.opp, "day": tokens.day,
            "fpts": stats[:, 0], **{k: stats[:, i] for k, i in c.items()},
            "win": tokens.win, "home": tokens.home,
        })
        sums = ["fpts", *c]
        tg = tg.groupby(["season", "team", "day"]).agg(
            {**{k: "sum" for k in sums}, "opp": "first", "win": "max", "home": "max"}
        ).reset_index()
        tg["poss"] = tg["FGA"] + 0.44 * tg["FTA"] + tg["TOV"] - tg["OREB"]
        allowed = tg[["season", "team", "day", "fpts", "PTS", "REB", "AST", "FG3M", "poss"]].rename(
            columns={"team": "opp", "fpts": "a_fpts", "PTS": "a_pts", "REB": "a_reb",
                     "AST": "a_ast", "FG3M": "a_fg3m", "poss": "a_poss"})
        tg = tg.merge(allowed, on=["season", "opp", "day"], how="left").fillna(0)
        tg = tg.sort_values(["season", "team", "day"]).reset_index(drop=True)
        feats = np.column_stack([
            tg["a_fpts"] / 250, tg["a_pts"] / 110, tg["a_reb"] / 45, tg["a_ast"] / 25,
            tg["a_fg3m"] / 12, (tg["poss"] + tg["a_poss"]) / 200, tg["fpts"] / 250,
            tg["win"], tg["home"],
        ]).astype(np.float32)
        tg_day = tg["day"].to_numpy()
        spans = {k: (v[0], v[-1] + 1) for k, v in tg.groupby(["season", "team"]).indices.items()}

        # Opponent of each target row: from the player's box-score line for that game.
        if opp is None:
            pid, day = df["pid"].to_numpy(np.int64), df["day"].to_numpy(np.int64)
            tok = np.minimum(np.searchsorted(tokens.key, pid * 1_000_000 + day), len(tokens.key) - 1)
            found = tokens.key[tok] == pid * 1_000_000 + day
            opp = tokens.opp[tok]
        else:
            opp = np.asarray(opp, object)
            found = np.ones(len(opp), bool)
        run = df["run"].to_numpy(np.int64)
        combos = pd.Series(df["season"].to_numpy()) + ":" + pd.Series(opp) + ":" + pd.Series(run).astype(str)
        combos[~found] = "missing"
        uniq, self.combo_of_row = np.unique(combos.to_numpy(), return_inverse=True)

        n = len(uniq)
        self.x = np.zeros((n, OPP_WINDOW, len(OPP_FEATURES)), np.float32)
        self.valid = np.zeros((n, OPP_WINDOW), bool)
        for i, combo in enumerate(uniq):
            if combo == "missing":
                continue
            s, t, r = combo.split(":")
            r = int(r)
            if (s, t) not in spans:
                continue
            a, b = spans[(s, t)]
            cut = a + int(np.searchsorted(tg_day[a:b], r))
            idx = np.arange(cut - 1, max(cut - OPP_WINDOW, a) - 1, -1)  # most recent first
            k = len(idx)
            if not k:
                continue
            self.x[i, :k, :-1] = feats[idx]
            self.x[i, :k, -1] = np.log1p(np.clip(r - tg_day[idx], 0, MAX_GAP_DAYS)) / np.log1p(MAX_GAP_DAYS)
            self.valid[i, :k] = True
        print(f"  matchup: {n} opponent-run windows, {(~found).sum()} rows without a game "
              f"line ({time.time() - t0:.0f}s)", flush=True)

    def batch(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.combo_of_row[rows]
        return _t(self.x[c]), _t(self.valid[c])


def mlp(n_in: int, n_out: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, 128), nn.GELU(), nn.Dropout(HEAD_DROPOUT),
        nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_out),
    )


class PointsModel(nn.Module):
    def __init__(self, n_features: int, n_row_query: int, d_model: int, rotation: bool = False,
                 matchup: bool = False, minutes: str = "off", pretrain_minutes: bool = False,
                 tm_features: int = len(TM_FEATURES)):
        """minutes: "off" (one output: points), "aux" (points + next-game minutes, the
        minutes loss only shapes the encoders), "factor" (points = minutes x rate, two
        log-multipliers on the baseline method's own minutes and rate; see decode()) or
        "budget" (factor, with minutes = a share of the team budget; see forward()).
        pretrain_minutes: the pretraining head also predicts next-game minutes."""
        super().__init__()
        self.minutes = minutes
        self.encoder = PlayerEncoder(n_features, d_model)
        # Pretraining head; with pretrain_minutes, output 1 is next-game minutes.
        self.next_game = mlp(d_model + len(BASIC_QUERY), 2 if pretrain_minutes else 1)
        self.rotation = RotationEncoder(d_model, tm_features) if rotation else None
        self.matchup = MatchupEncoder(d_model) if matchup else None
        if minutes == "budget":
            if not rotation:
                raise ValueError("minutes=budget needs the rotation encoder")
            self.slot_logit = nn.Linear(d_model, 1)  # learned change to a teammate's claim
            nn.init.zeros_(self.slot_logit.weight)
            nn.init.zeros_(self.slot_logit.bias)
            self.log_budget = nn.Parameter(torch.tensor(math.log(TEAM_MINUTES)))
        n_head = d_model * (1 + rotation + matchup) + len(BASIC_QUERY) + 1 + n_row_query
        self.head = mlp(n_head, 1 if minutes == "off" else 2)  # fine-tuning head
        # Start the fine-tuning output at exactly zero: in residual mode the model
        # begins as the baseline method; in direct mode, as the average game; in factor
        # mode, as the baseline method.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def pretrain_forward(self, x, q):
        """Next-game z-scores at every position: x B x L x F, q B x L x Q -> B x L x
        (points[, minutes])."""
        h = self.encoder(x)
        return self.next_game(torch.cat([h, q], -1))

    def forward(self, x, length, which, q_basic, q_row, tm=None, op=None, m0=None):
        """Head output (POINT_SCALE units) per target game.

        x/length: one history per player-run; which: the history each target row uses;
        tm: (teammate features, valid mask) per player-run, if the rotation encoder is on;
        op: (opponent-game features, valid mask) per row, if the matchup encoder is on;
        m0: the baseline method's minutes per row (needed for minutes=budget).
        """
        h = self.encoder(x)
        state = h[torch.arange(len(h)), length - 1]
        last = state[which]
        parts = [last]
        slots = None
        if self.rotation is not None:
            if self.minutes == "budget":
                summary, slots = self.rotation(*tm, state, slots=True)
            else:
                summary = self.rotation(*tm, state)
            parts.append(summary[which])
        if self.matchup is not None:
            parts.append(self.matchup(*op, last, q_basic))
        generic = self.next_game(torch.cat([last, q_basic], -1))[:, :1]
        out = self.head(torch.cat([*parts, q_basic, generic, q_row], -1))
        if self.minutes == "off":
            return out.squeeze(-1)
        if self.minutes == "budget":
            # Minutes = budget x softmax share among the player and his teammates. Claims
            # start at log(minutes): his own baseline minutes, and each teammate's recent
            # minutes x share of recent team games played (out-streak teammates claim
            # little). Output 0 becomes log(minutes / m0), as in factor mode.
            tm_x, tm_valid = tm
            prior = tm_x[..., TM_MIN5] * 36.0 * tm_x[..., TM_PLAYED5]
            claim = torch.log1p(prior) + self.slot_logit(slots).squeeze(-1)
            claim = claim.masked_fill(~tm_valid, float("-inf"))[which]
            own = torch.log1p(m0) + out[:, 0]
            share = torch.softmax(torch.cat([own[:, None], claim], 1), 1)[:, 0]
            minutes = (self.log_budget.exp() * share).clamp(0.5, 48.0)
            out = torch.stack([torch.log(minutes / m0), out[:, 1]], 1)
        return out


def decode(out, minutes: str, target: str, baseline, offset: float, m0):
    """Head output -> (points, minutes or None), as torch tensors.

    baseline: the hand-built method's points; m0: its minutes (ewma5_mpg); offset: the
    average game (direct mode). In factor mode baseline = m0 x rate, so scaling both parts
    by exp(output) starts the model at exactly the baseline method.
    """
    if minutes == "off":
        return (baseline if target == "residual" else offset) + POINT_SCALE * out, None
    if minutes == "aux":
        base = baseline if target == "residual" else offset
        return base + POINT_SCALE * out[:, 0], m0 + POINT_SCALE * out[:, 1]
    # factor and budget: output 0 = log minutes multiplier, output 1 = log rate multiplier.
    mult = torch.exp(out.clamp(-3.0, 3.0))
    return baseline * mult[:, 0] * mult[:, 1], m0 * mult[:, 0]


# --- Pretraining ------------------------------------------------------------------------


def pretrain(model: PointsModel, tokens: Tokens, last_season: str, epochs: int,
             rng: np.random.Generator) -> None:
    in_range = (tokens.season >= PRETRAIN_START) & (tokens.season <= last_season)
    idx = np.flatnonzero(in_range)
    # Chunks of each career, overlapping by half a window. A player's games in range
    # are contiguous in the token table (sorted by player, then day).
    pid = tokens.pid[idx]
    starts, career_end = [], []
    bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        for s in range(0, b - a - 1, SEQ_LEN // 2):
            starts.append(idx[a] + s)
            career_end.append(idx[b - 1] + 1)
    starts, career_end = np.array(starts), np.array(career_end)
    print(f"  pretraining on {PRETRAIN_START}..{last_season}: {len(idx)} games, "
          f"{len(starts)} sequences", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=PRETRAIN_LR, weight_decay=WEIGHT_DECAY)
    n_batches = math.ceil(len(starts) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, PRETRAIN_LR, total_steps=epochs * n_batches)
    model.train()
    for epoch in range(epochs):
        t0, total, count = time.time(), 0.0, 0
        for b in np.array_split(rng.permutation(len(starts)), n_batches):
            s = starts[b]
            # Window of SEQ_LEN + 1 games: inputs are games 0..L-1, targets games 1..L.
            n = np.minimum(s + SEQ_LEN + 1, career_end[b]) - s
            pos = s[:, None] + np.arange(SEQ_LEN + 1)[None, :]
            valid = np.arange(SEQ_LEN + 1)[None, :] < n[:, None]
            pos = np.where(valid, pos, 0)
            x = tokens.features[pos[:, :-1]]
            x[~valid[:, :-1]] = 0.0
            nxt = pos[:, 1:]
            q = np.stack([tokens.log_gap[nxt], tokens.home[nxt], tokens.b2b[nxt],
                          tokens.new_season[nxt]], -1)
            y = (tokens.points[nxt] - tokens.points_mean) / tokens.points_sd
            m = _t(valid[:, 1:])
            pred = model.pretrain_forward(_t(x), _t(q))
            loss = ((pred[..., 0] - _t(y)) ** 2)[m].mean()
            if pred.shape[-1] > 1:  # next-game minutes, z-scored like the token feature
                y_min = _t(tokens.features[nxt, MIN_COL])
                loss_min = ((pred[..., 1] - y_min) ** 2)[m].mean()
                # Report the points part only, comparable with points-only pretraining.
                loss, shown = loss + MINUTES_WEIGHT * loss_min, loss
            else:
                shown = loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += shown.item() * m.sum().item()
            count += m.sum().item()
        rmse = math.sqrt(total / count) * tokens.points_sd
        print(f"    pretrain epoch {epoch + 1}: next-game RMSE {rmse:.2f} pts "
              f"({time.time() - t0:.0f}s)", flush=True)


def cached_pretrain(model: PointsModel, tokens: Tokens, last_season: str, args, seed: int,
                    rng: np.random.Generator) -> None:
    """Pretrain, or load the encoder and next-game head pretrained earlier with the same
    seed, data and settings. Pretraining doesn't depend on the fine-tuning design, so
    every variant with the same seed shares one pretrained encoder."""
    path = CHECKPOINT_DIR / (f"nn_pretrain_{args.scoring}_{PRETRAIN_START}_{last_season}_d{args.d_model}"
                        f"_L{SEQ_LEN}_e{args.pretrain_epochs}"
                        f"{'_min' if args.pretrain_minutes else ''}_s{seed}.pt")
    parts = {"encoder": model.encoder, "next_game": model.next_game}
    if path.exists():
        state = torch.load(path, weights_only=True)
        for name, module in parts.items():
            module.load_state_dict(state[name])
        print(f"  pretrained encoder loaded from {path.name}", flush=True)
        return
    pretrain(model, tokens, last_season, args.pretrain_epochs, rng)
    torch.save({name: module.state_dict() for name, module in parts.items()}, path)


# --- Fine-tuning ------------------------------------------------------------------------


class RowData:
    """Fine-tuning inputs for gbm_model's daily rows, as arrays.

    Rows of one player-run (same season, run day, player: one per remaining game) are
    contiguous, and form a group that shares one encoded history.
    """

    def __init__(self, df: pd.DataFrame, tokens: Tokens):
        key = df["season"] + ":" + df["run"].astype(str) + ":" + df["pid"].astype(str)
        k = key.to_numpy()
        first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        if len(first) != key.nunique():
            raise ValueError("Rows of a player-run must be contiguous")
        self.start, self.end = tokens.history_end(
            df["pid"].to_numpy()[first], df["run"].to_numpy()[first]
        )
        if (self.end - self.start < 1).any():
            raise ValueError("Every row needs at least one earlier game")
        self.group_start = np.r_[first, len(df)]
        self.group_season = df["season"].to_numpy()[first]
        self.group_pid = df["pid"].to_numpy(np.int64)[first]
        self.group_run = df["run"].to_numpy(np.int64)[first]

        group_of_row = np.repeat(np.arange(len(first)), np.diff(self.group_start))
        last = self.end[group_of_row] - 1
        gap = np.clip(df["day"].to_numpy() - tokens.day[last], 0, MAX_GAP_DAYS)
        self.q_basic = np.column_stack([
            np.log1p(gap), df["home"].to_numpy(float), df["b2b"].to_numpy(float),
            (tokens.season[last] != df["season"].to_numpy()).astype(float),
        ]).astype(np.float32)
        self.raw_rows = df[ROW_QUERY].astype(float).to_numpy()
        self.nan_cols = np.isnan(self.raw_rows).any(0)
        self.baseline = df["baseline"].to_numpy(np.float32)
        self.points = df["points"].to_numpy(np.float32)
        # The baseline method's minutes, and the minutes actually played (every row is a
        # game played, so it has a box-score line).
        self.base_minutes = np.maximum(df["ewma5_mpg"].to_numpy(np.float32), 1.0)
        pos = np.searchsorted(tokens.key, df["pid"].to_numpy(np.int64) * 1_000_000
                              + df["day"].to_numpy(np.int64))
        pos = np.minimum(pos, len(tokens.key) - 1)
        found = tokens.key[pos] == df["pid"].to_numpy(np.int64) * 1_000_000 + df["day"].to_numpy()
        self.minutes = np.where(found, tokens._stats[pos, MIN_COL], np.nan).astype(np.float32)
        if not found.all():
            print(f"  warning: {(~found).sum()} rows without a box-score line (no minutes target)")

    def groups_in(self, seasons) -> np.ndarray:
        return np.flatnonzero(np.isin(self.group_season, list(seasons)))

    def rows_of(self, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(row indices, index into `groups` for each row)."""
        counts = self.group_start[groups + 1] - self.group_start[groups]
        which = np.repeat(np.arange(len(groups)), counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return self.group_start[groups][which] + offset, which

    def row_query_stats(self, train_groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and SD of each ROW_QUERY feature over training rows."""
        rows, _ = self.rows_of(train_groups)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(self.raw_rows[rows], 0)
            sd = np.nanstd(self.raw_rows[rows], 0)
        # Features never observed in training (Vegas before 2022-23) stay at 0 + flag.
        return np.nan_to_num(mu), np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)


def row_query(raw: np.ndarray, mu: np.ndarray, sd: np.ndarray, nan_cols: np.ndarray) -> np.ndarray:
    """Row features z-scored with training statistics, NaN -> 0, plus a missing flag for
    every feature that can be missing (e.g. Vegas lines)."""
    z = (raw - mu) / sd
    missing = np.isnan(z)
    z[missing] = 0.0
    return np.column_stack([z, missing[:, nan_cols]]).astype(np.float32)


def batches(n: int, rng: np.random.Generator | None):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    return np.array_split(order, max(math.ceil(n / BATCH), 1))


class Trainer:
    def __init__(self, model: PointsModel, data: RowData, tokens: Tokens, q_row: np.ndarray,
                 target: str, rotation: "Rotation | None" = None,
                 matchup: "Matchup | None" = None):
        self.model, self.data, self.tokens, self.q_row = model, data, tokens, q_row
        self.target, self.rotation, self.matchup = target, rotation, matchup
        self.offset = tokens.points_mean
        self.minutes_pred = None  # predicted minutes of the last run(), if the model has them

    def predict_rows(self, rows, which, x, length, groups):
        """(points, minutes or None) per row."""
        d = self.data
        tm = self.rotation.batch(groups) if self.rotation is not None else None
        op = self.matchup.batch(rows) if self.matchup is not None else None
        m0 = _t(d.base_minutes[rows])
        out = self.model(_t(x), _t(length), _t(which),
                         _t(d.q_basic[rows]), _t(self.q_row[rows]), tm, op, m0)
        return decode(out, self.model.minutes, self.target, _t(d.baseline[rows]),
                      self.offset, m0)

    def run(self, groups, rng=None, opt=None, sched=None) -> tuple[np.ndarray, np.ndarray]:
        """Train one epoch (if opt) or predict over player-run `groups`."""
        self.model.train(opt is not None)
        all_rows, all_pred, all_min = [], [], []
        with torch.set_grad_enabled(opt is not None):
            for b in batches(len(groups), rng):
                g = groups[b]
                rows, which = self.data.rows_of(g)
                x, length = self.tokens.gather(self.data.start[g], self.data.end[g])
                pred, mins = self.predict_rows(rows, which, x, length, g)
                if opt is not None:
                    y = _t(self.data.points[rows])
                    loss = ((pred - y) / POINT_SCALE).pow(2).mean()
                    if mins is not None:
                        y_min = _t(self.data.minutes[rows])
                        ok = ~torch.isnan(y_min)
                        loss = loss + MINUTES_WEIGHT * ((mins - y_min)[ok] / POINT_SCALE).pow(2).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                all_rows.append(rows)
                all_pred.append(pred.detach().cpu().numpy())
                if mins is not None:
                    all_min.append(mins.detach().cpu().numpy())
        self.minutes_pred = np.concatenate(all_min) if all_min else None
        return np.concatenate(all_rows), np.concatenate(all_pred)


def make_optimizer(model: PointsModel, lr: float, encoder_lr_mult: float):
    encoder = list(model.encoder.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": rest, "lr": lr}]
    if encoder_lr_mult > 0:
        groups.append({"params": encoder, "lr": lr * encoder_lr_mult})
    else:
        for p in encoder:
            p.requires_grad_(False)
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY), [g["lr"] for g in groups]


def week_mae(data: RowData, groups: np.ndarray, rows: np.ndarray, pred: np.ndarray) -> float:
    """Rest-of-week MAE: error of each player-run's summed prediction."""
    group = np.searchsorted(data.group_start, rows, side="right") - 1
    _, idx = np.unique(group, return_inverse=True)
    g_pred = np.bincount(idx, weights=pred)
    g_true = np.bincount(idx, weights=data.points[rows])
    return float(np.mean(np.abs(g_pred - g_true)))


def train_model(args, seed: int, tokens: Tokens, data: RowData, last_season: str,
                epochs: int, val_groups: np.ndarray | None = None, rotation=None,
                matchup=None, checkpoint=None):
    """Pretrain (unless disabled) and fine-tune on seasons up to last_season.

    With `checkpoint` (a path), load the fine-tuned weights from it if it exists instead
    of training, and save them to it after training otherwise.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokens.normalize(last_season)
    train_groups = data.groups_in(seasons_between(TRAIN_START, last_season))
    if args.max_groups:
        train_groups = np.sort(rng.choice(train_groups, min(args.max_groups, len(train_groups)),
                                          replace=False))
    mu, sd = data.row_query_stats(train_groups)
    q_row = row_query(data.raw_rows, mu, sd, data.nan_cols)
    model = PointsModel(tokens.features.shape[1], q_row.shape[1], args.d_model,
                        rotation=rotation is not None, matchup=matchup is not None,
                        minutes=args.minutes, pretrain_minutes=args.pretrain_minutes,
                        tm_features=rotation.n_features if rotation is not None else len(TM_FEATURES))
    model = model.to(_DEVICE)
    if checkpoint is not None and checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        print(f"  fine-tuned model loaded from {checkpoint.name}", flush=True)
        trainer = Trainer(model, data, tokens, q_row, args.target, rotation, matchup)
        trainer.row_stats, trainer.val_pred = (mu, sd), None
        return trainer, []
    if not args.no_pretrain:
        cached_pretrain(model, tokens, last_season, args, seed, rng)
    # Fresh streams for fine-tuning, so results don't depend on whether pretraining
    # ran or came from the cache.
    torch.manual_seed(seed + 10_000)
    rng = np.random.default_rng(seed + 10_000)
    trainer = Trainer(model, data, tokens, q_row, args.target, rotation, matchup)
    trainer.row_stats = (mu, sd)
    opt, peak = make_optimizer(model, args.lr, args.encoder_lr_mult)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, peak, total_steps=epochs * len(batches(len(train_groups), None))
    )
    print(f"  fine-tuning on {TRAIN_START}..{last_season}: {len(train_groups)} player-runs",
          flush=True)
    history = []
    trainer.val_pred = None
    for epoch in range(epochs):
        t0 = time.time()
        rows, pred = trainer.run(train_groups, rng, opt, sched)
        train_rmse = float(np.sqrt(np.mean((pred - data.points[rows]) ** 2)))
        msg = f"    epoch {epoch + 1}: train RMSE {train_rmse:.3f}"
        if val_groups is not None:
            vrows, vpred = trainer.run(val_groups)
            v = {
                "val_rmse": float(np.sqrt(np.mean((vpred - data.points[vrows]) ** 2))),
                "base_rmse": float(np.sqrt(np.mean((data.baseline[vrows] - data.points[vrows]) ** 2))),
                "val_week": week_mae(data, val_groups, vrows, vpred),
                "base_week": week_mae(data, val_groups, vrows, data.baseline[vrows]),
            }
            # Minutes MAE: the model's minutes output if it has one; the baseline method's
            # minutes (ewma5_mpg) for reference either way.
            y_min = data.minutes[vrows]
            ok = ~np.isnan(y_min)
            v["base_min_mae"] = float(np.mean(np.abs(data.base_minutes[vrows] - y_min)[ok]))
            if trainer.minutes_pred is not None:
                v["val_min_mae"] = float(np.mean(np.abs(trainer.minutes_pred - y_min)[ok]))
            history.append(v)
            trainer.val_pred = (vrows, vpred)
            msg += (f"  val RMSE {v['val_rmse']:.3f} (baseline {v['base_rmse']:.3f})"
                    f"  val week MAE {v['val_week']:.3f} (baseline {v['base_week']:.3f})")
            if "val_min_mae" in v:
                msg += f"  val min MAE {v['val_min_mae']:.2f} (baseline {v['base_min_mae']:.2f})"
        print(f"{msg}  ({time.time() - t0:.0f}s)", flush=True)
    if checkpoint is not None:
        torch.save(model.state_dict(), checkpoint)
        print(f"  saved fine-tuned model to {checkpoint.name}", flush=True)
    return trainer, history


def variant_label(args) -> str:
    parts = [args.target]
    if args.rotation:
        parts.append("+rotation")
    if args.matchup:
        parts.append("+matchup")
    if args.tm_positions:
        parts.append("+tm pos")
    if args.minutes != "off":
        parts.append(f"+min{args.minutes}")
    if args.pretrain_minutes:
        parts.append("+pretrain min")
    if args.no_pretrain:
        parts.append("no pretrain")
    if args.encoder_lr_mult != 1.0:
        parts.append("frozen encoder" if args.encoder_lr_mult == 0
                     else f"encoder lr x{args.encoder_lr_mult:g}")
    if args.lr != FINETUNE_LR:
        parts.append(f"lr {args.lr:g}")
    if args.d_model != 64:
        parts.append(f"d={args.d_model}")
    return ", ".join(parts)


def variant_slug(label: str) -> str:
    return label.replace(", ", "_").replace("+", "").replace(" ", "_")


def model_checkpoint(args, label: str, last: str, seed: int):
    """Path of a fine-tuned model: one per design, epochs, last training season, seed."""
    if args.max_groups:
        return None  # smoke tests aren't worth keeping
    name = (f"nn_final_{args.scoring}_{variant_slug(label)}_ep{args.epochs}"
            f"_pre{0 if args.no_pretrain else args.pretrain_epochs}_d{args.d_model}"
            f"_..{last}_s{seed}.pt")
    return CHECKPOINT_DIR / name


def live_nn_path(scoring: str):
    return CHECKPOINT_DIR / f"nn_live_{scoring}.pt"


def save_live_model(args, label: str, tokens: Tokens, data: RowData, last: str,
                    rotation=None, matchup=None) -> None:
    """Train on every season through `last` (one model per seed) and save for LiveTransformer."""
    states = []
    for seed in args.seeds:
        print(f"\nLive model {label}, seed {seed}: train ..{last}", flush=True)
        trainer, _ = train_model(args, seed, tokens, data, last, args.epochs, rotation=rotation,
                                 matchup=matchup)
        states.append({k: v.detach().clone() for k, v in trainer.model.state_dict().items()})
    mu, sd = trainer.row_stats
    checkpoint = {
        "label": label, "target": args.target, "scoring": args.scoring, "epochs": args.epochs,
        "seeds": list(args.seeds), "seasons": [TRAIN_START, last], "d_model": args.d_model,
        "n_features": int(tokens.features.shape[1]), "n_row_query": int(trainer.q_row.shape[1]),
        "row_query": ROW_QUERY, "row_mu": mu.tolist(), "row_sd": sd.tolist(),
        "nan_cols": data.nan_cols.tolist(), "stat_mu": tokens.stat_mu.tolist(),
        "stat_sd": tokens.stat_sd.tolist(), "states": states,
        "rotation": rotation is not None, "matchup": matchup is not None,
        "minutes": args.minutes, "pretrain_minutes": args.pretrain_minutes,
        "tm_positions": rotation is not None and rotation.positions,
    }
    path = live_nn_path(args.scoring)
    torch.save(checkpoint, path)
    print(f"Saved live transformer ({label}, {args.epochs} epochs, {len(states)} seed(s), "
          f"trained {TRAIN_START}..{last}) to {path}")


# --- As an evaluated predictor ----------------------------------------------------------


DEFAULT_EPOCHS = 4
_SHARED: dict = {}  # id(dataset) -> (Dataset, Tokens, RowData, {positions: Rotation}, Matchup)


def _shared(data):
    """Tokens and fine-tuning arrays for a Dataset, built once and shared by every
    transformer variant evaluated on it."""
    key = id(data)
    if key not in _SHARED or _SHARED[key][0] is not data:
        print("Loading game tokens", flush=True)
        tokens = Tokens(data.seasons[-1], data.system)
        _SHARED[key] = (data, tokens, RowData(data.rows, tokens), {}, None)
    return _SHARED[key]


def _rotation(data, positions: bool) -> "Rotation":
    _, tokens, rows, rotations, _ = _shared(data)
    if positions not in rotations:
        rotations[positions] = Rotation(tokens, rows, positions=positions)
    return rotations[positions]


def _matchup(data) -> "Matchup":
    d, tokens, rows, rotations, matchup = _shared(data)
    if matchup is None:
        matchup = Matchup(tokens, data.rows)
        _SHARED[id(data)] = (d, tokens, rows, rotations, matchup)
    return matchup


def parse_options(name: str) -> SimpleNamespace:
    args = SimpleNamespace(
        target="direct", rotation=True, matchup=True, tm_positions=False, minutes="off",
        pretrain_minutes=False, no_pretrain=False, encoder_lr_mult=1.0, lr=FINETUNE_LR,
        d_model=64, epochs=DEFAULT_EPOCHS, pretrain_epochs=PRETRAIN_EPOCHS, seeds=[0],
        max_groups=None, monitor=False, scoring=DEFAULT_SYSTEM,
    )
    for opt in name.split()[1:]:
        key, _, value = opt.partition("=")
        if opt in ("residual", "direct"):
            args.target = opt
        elif opt == "plain":
            args.rotation = args.matchup = False
        elif opt in ("-rotation", "-matchup"):
            setattr(args, opt[1:], False)
        elif opt in ("tm-positions", "pretrain-minutes", "no-pretrain", "monitor"):
            setattr(args, opt.replace("-", "_"), True)
        elif key == "minutes" and value in ("off", "aux", "factor", "budget"):
            args.minutes = value
        elif key in ("epochs", "d", "max-groups"):
            setattr(args, {"d": "d_model", "max-groups": "max_groups"}.get(key, key), int(value))
        elif key == "seeds":
            args.seeds = [int(v) for v in value.split(",")]
        elif key in ("lr", "encoder-lr"):
            setattr(args, "lr" if key == "lr" else "encoder_lr_mult", float(value))
        else:
            raise ValueError(f"Unknown transformer option '{opt}' in '{name}' "
                             "(see predictor/transformer.py's docstring)")
    if args.tm_positions and not args.rotation:
        raise ValueError("tm-positions needs the rotation encoder")
    if args.minutes == "budget" and not args.rotation:
        raise ValueError("minutes=budget needs the rotation encoder")
    return args


class TransformerPredictor(Predictor):
    trainable = True

    def __init__(self, name: str, args: SimpleNamespace):
        self.name, self.args = name, args
        self.label = variant_label(args)
        self.trainers: list = []

    @classmethod
    def from_name(cls, name: str) -> "TransformerPredictor":
        return cls(name, parse_options(name))

    def _parts(self, data):
        if not data.daily:
            raise ValueError("The transformer is trained on the daily protocol only")
        self.args.scoring = data.scoring
        _, tokens, rows, _, _ = _shared(data)
        rotation = _rotation(data, self.args.tm_positions) if self.args.rotation else None
        matchup = _matchup(data) if self.args.matchup else None
        return tokens, rows, rotation, matchup

    def fit(self, data, season: str) -> None:
        tokens, rows, rotation, matchup = self._parts(data)
        last = previous_season(season)
        val = None
        if self.args.monitor:
            val = rows.groups_in([season])
            if self.args.max_groups:
                val = val[:: max(len(val) // self.args.max_groups, 1)]
        print(f"Variant: {self.label}   seeds {self.args.seeds}", flush=True)
        self.trainers = []
        for seed in self.args.seeds:
            print(f"\nRun {self.label}, seed {seed}: train ..{last}"
                  + (f", validate {season}" if val is not None else ""), flush=True)
            ckpt = None if val is not None else model_checkpoint(self.args, self.label, last, seed)
            trainer, _ = train_model(self.args, seed, tokens, rows, last, self.args.epochs, val,
                                     rotation, matchup, checkpoint=ckpt)
            self.trainers.append(trainer)

    def predict(self, data, season: str) -> np.ndarray:
        _, rows, _, _ = self._parts(data)
        groups = rows.groups_in([season])
        out = np.zeros(len(data.rows))
        for trainer in self.trainers:  # average over seeds
            idx, pred = trainer.run(groups)
            out[idx] += pred / len(self.trainers)
        return out[data.season_mask(season)]

    def save_live(self, data) -> None:
        tokens, rows, rotation, matchup = self._parts(data)
        save_live_model(self.args, self.label, tokens, rows, data.seasons[-1], rotation, matchup)


# --- Live predictions for optimize_lineup.py --------------------------------------------

# Past seasons loaded for game histories: enough for SEQ_LEN games for nearly everyone.
HISTORY_SEASONS = 4


class LiveTransformer(LiveFeatures):
    """Per-game transformer predictions (seed-averaged) over the matchup window.

    Uses the same inputs the transformer is trained on:
    - the player's last SEQ_LEN games (box-score tokens) from recent past seasons plus
      this season's box scores, z-scored with the training statistics in the checkpoint;
    - the same per-game row features as LightGBM (LiveFeatures), z-scored the same way;
    - if the model has them, the rotation encoder's teammate sets (this season's team
      games before today) and the matchup encoder's opponent windows (the opponent from
      today's ESPN schedule, its games this season before today).
    """

    def __init__(self, espn_year: int, today: date | None = None, scoring: str = DEFAULT_SYSTEM):
        path = live_nn_path(scoring)
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found; train it with "
                "`python -m training.train_live --method transformer`."
            )
        ckpt = torch.load(path, weights_only=True)
        if ckpt["row_query"] != ROW_QUERY:
            raise ValueError(f"{path.name} was trained with different row features; retrain it.")
        self.ckpt = ckpt
        self.label = ckpt["label"]
        self.rotation = bool(ckpt.get("rotation", False))
        self.matchup = bool(ckpt.get("matchup", False))
        self.minutes = ckpt.get("minutes", "off")
        self.tm_positions = bool(ckpt.get("tm_positions", False))
        self.models = []
        for state in ckpt["states"]:
            model = PointsModel(ckpt["n_features"], ckpt["n_row_query"], ckpt["d_model"],
                                rotation=self.rotation, matchup=self.matchup,
                                minutes=self.minutes,
                                pretrain_minutes=ckpt.get("pretrain_minutes", False),
                                tm_features=len(TM_FEATURES)
                                + (len(TM_POSITION_FEATURES) if self.tm_positions else 0))
            model.load_state_dict(state)
            model = model.to(_DEVICE)
            model.eval()
            self.models.append(model)
        super().__init__(espn_year, today, scoring)

        # Token table: recent past seasons + this season's games before today.
        frames, s = [], self.season
        for _ in range(HISTORY_SEASONS):
            s = previous_season(s)
            try:
                frames.append(load_season_box_scores(s).assign(season=s))
            except Exception:
                break
        frames.append(self.box.assign(season=self.season))
        box = pd.concat(frames[::-1], ignore_index=True)
        self.tokens = Tokens(self.season, get_scoring_system(ckpt["scoring"]), box=box)
        self.tokens.set_normalization(np.array(ckpt["stat_mu"]), np.array(ckpt["stat_sd"]))

    def predict(
        self, raw_players: list, espn_logs: dict[int, GameLog], dates: list[date]
    ) -> dict[int, dict[date, float]]:
        """ESPN player id -> {date: predicted fantasy points} for each game in `dates`."""
        rows, keys, scale_inputs = self.build_rows(raw_players, espn_logs, dates)
        if not rows:
            return {}
        # Drop players with no game token before today (e.g. only 0-minute lines).
        row_pid = np.array([k["pid"] for k in keys], np.int64)
        start, end = self.tokens.history_end(row_pid, np.full(len(row_pid), self.run))
        ok = end > start
        rows = [r for r, o in zip(rows, ok) if o]
        keys = [k for k, o in zip(keys, ok) if o]
        if not rows:
            return {}

        tok, ck = self.tokens, self.ckpt
        row_pid = np.array([k["pid"] for k in keys], np.int64)
        pids, which = np.unique(row_pid, return_inverse=True)
        start, end = tok.history_end(pids, np.full(len(pids), self.run))
        x, length = tok.gather(start, end)
        last = (end - 1)[which]
        day = np.array([k["day"] for k in keys])
        q_basic = np.column_stack([
            np.log1p(np.clip(day - tok.day[last], 0, MAX_GAP_DAYS)),
            [float(k["home"]) for k in keys],
            [float(k["b2b"]) for k in keys],
            (tok.season[last] != self.season).astype(float),
        ]).astype(np.float32)
        raw = pd.DataFrame(rows)[ROW_QUERY].astype(float).to_numpy()
        q_row = row_query(raw, np.array(ck["row_mu"]), np.array(ck["row_sd"]),
                          np.array(ck["nan_cols"], bool))

        args = [_t(a) for a in (x, length, which, q_basic, q_row)]
        tm = op = None
        if self.rotation:
            groups = SimpleNamespace(end=end, group_season=np.full(len(pids), self.season, object),
                                     group_run=np.full(len(pids), self.run, np.int64),
                                     group_pid=pids)
            tm = Rotation(tok, groups, positions=self.tm_positions).batch(np.arange(len(pids)))
        if self.matchup:
            targets = pd.DataFrame({"season": self.season, "run": self.run, "pid": row_pid,
                                    "day": day})
            op = Matchup(tok, targets, opp=[k["opp"] for k in keys]).batch(np.arange(len(keys)))
        baseline = torch.tensor([k["baseline"] for k in keys], dtype=torch.float32, device=_DEVICE)
        m0 = torch.tensor([max(r["ewma5_mpg"], 1.0) for r in rows], dtype=torch.float32, device=_DEVICE)
        with torch.no_grad():
            pred = np.mean([decode(m(*args, tm, op, m0), self.minutes, ck["target"], baseline,
                                   tok.points_mean, m0)[0].cpu().numpy() for m in self.models], axis=0)
        return self.finish(keys, pred, scale_inputs)
