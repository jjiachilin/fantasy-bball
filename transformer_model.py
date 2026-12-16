"""Transformer player encoder for per-game fantasy points: develop, then score once.

A causal transformer reads a player's raw game history (box-score tokens); a head
turns its summary plus facts about an upcoming game into a points prediction.

Training a model = two steps, both using only seasons before the one it predicts:
  1. Pretraining (next-game prediction) on every career game log from 1996-97 up to
     the last allowed season: each position of the causal encoder predicts the
     player's next game. Needs box scores only.
  2. Fine-tuning on gbm_model.py's daily-protocol rows (2015-16 up to the last allowed
     season): for each player on each run day, the encoder reads his last SEQ_LEN games
     before the run day and the head predicts each remaining game through Sunday from
     the encoder output plus game facts (days ahead, home, back-to-back, opponent
     factor, Vegas lines 0-1 days ahead, teammates out, ...). By default the head
     predicts a correction to the best hand-built method, starting at zero.

Two stages:
  --stage dev    Train on 2015-16..2021-22 (pretraining through 2021-22) and validate
                 on DEV_VAL_SEASON (2022-23) after every epoch. Use this to choose the
                 design and the number of epochs; the test seasons are never touched.
  --stage final  For each test season (2023-24..2025-26), train the chosen design on
                 every earlier season for a fixed --epochs, predict the season, and
                 report against the baseline and LightGBM (saved by gbm_model.py) on
                 identical rows.

    python transformer_model.py --stage dev
    python transformer_model.py --stage dev --target direct --seeds 0 1
    python transformer_model.py --stage dev --no-pretrain
    python transformer_model.py --stage dev --encoder-lr-mult 0      # frozen encoder
    python transformer_model.py --stage final --epochs 3
    python plot_training.py --log data/nn_dev_default.txt            # loss curves
"""

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from backtest import CACHE_DIR, load_season_box_scores, previous_season
from fantasy_points import DEFAULT_SYSTEM, DOUBLE_DIGIT_STATS, SYSTEMS, get_scoring_system
from gbm_model import TRAIN_START, load_dataset, report, seasons_between

PRETRAIN_START = "1996-97"
DEV_VAL_SEASON = "2022-23"
FINAL_TEST_SEASONS = ["2023-24", "2024-25", "2025-26"]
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

    def __init__(self, last_season: str, system):
        frames = []
        for s in seasons_between(PRETRAIN_START, last_season):
            box = load_season_box_scores(s)
            box = box[box["MIN"].fillna(0) > 0].copy()
            box["season"] = s
            frames.append(box)
        box = pd.concat(frames, ignore_index=True)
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
        print(f"  token table: {len(box)} player-games, {self._stats.shape[1] + len(TOKEN_FLAGS)}"
              " features per game")

    def normalize(self, last_season: str) -> None:
        """z-score box stats with statistics from PRETRAIN_START..last_season only."""
        fit = (self.season >= PRETRAIN_START) & (self.season <= last_season)
        mu, sd = self._stats[fit].mean(0), self._stats[fit].std(0) + 1e-6
        self.points_mean, self.points_sd = float(mu[0]), float(sd[0])
        self.features = np.column_stack([(self._stats - mu) / sd, self._flags]).astype(np.float32)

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

    def __init__(self, d_model: int):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(len(TM_FEATURES), d_model), nn.GELU(),
                                   nn.Linear(d_model, d_model))
        self.null = nn.Parameter(torch.zeros(1, 1, d_model))  # "no teammates" slot
        self.layer = nn.TransformerEncoderLayer(d_model, N_HEADS, 2 * d_model, 0.0,
                                                batch_first=True, norm_first=True)
        self.query = nn.Linear(d_model, d_model)
        self.attend = nn.MultiheadAttention(d_model, N_HEADS, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tm_x, tm_valid, player):
        """tm_x G x T x F, tm_valid G x T (bool), player G x D -> G x D."""
        h = torch.cat([self.null.expand(len(tm_x), 1, -1), self.embed(tm_x)], 1)
        pad = ~torch.cat([torch.ones(len(tm_x), 1, dtype=torch.bool), tm_valid], 1)
        h = self.layer(h, src_key_padding_mask=pad)
        out, _ = self.attend(self.query(player)[:, None], h, h, key_padding_mask=pad)
        return self.norm(out[:, 0])


class Rotation:
    """Teammate sets per player-run, using only team games before the run day.

    One set per (season, team, run day), shared by that team's players; each player's
    own slot is masked out at batch time.
    """

    def __init__(self, tokens: Tokens, data: "RowData"):
        t0 = time.time()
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
        self.x = np.zeros((n, MAX_TEAMMATES, len(TM_FEATURES)), np.float32)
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
            order = np.argsort(-feats[:, 2])[:MAX_TEAMMATES]
            self.x[i, : len(order)] = feats[order]
            self.pids[i, : len(order)] = pids[order]
        self.group_pid = data.group_pid
        print(f"  rotation: {n} team-run rosters ({time.time() - t0:.0f}s)", flush=True)

    def batch(self, groups: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.combo_of_group[groups]
        valid = (self.pids[c] >= 0) & (self.pids[c] != self.group_pid[groups][:, None])
        return torch.from_numpy(self.x[c]), torch.from_numpy(valid)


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
        pad = ~torch.cat([torch.ones(len(op_x), 1, dtype=torch.bool), op_valid], 1)
        h = self.layer(h, src_key_padding_mask=pad)
        q = self.query(torch.cat([player, q_basic], -1))[:, None]
        out, _ = self.attend(q, h, h, key_padding_mask=pad)
        return self.norm(out[:, 0])


class Matchup:
    """Opponent's last OPP_WINDOW games (this season, before the run day) per target row."""

    def __init__(self, tokens: Tokens, data: "RowData", df: pd.DataFrame):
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
        pid, day = df["pid"].to_numpy(np.int64), df["day"].to_numpy(np.int64)
        tok = np.minimum(np.searchsorted(tokens.key, pid * 1_000_000 + day), len(tokens.key) - 1)
        found = tokens.key[tok] == pid * 1_000_000 + day
        run = df["run"].to_numpy(np.int64)
        combos = pd.Series(df["season"].to_numpy()) + ":" + pd.Series(tokens.opp[tok]) + ":" + pd.Series(run).astype(str)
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
        return torch.from_numpy(self.x[c]), torch.from_numpy(self.valid[c])


def mlp(n_in: int, n_out: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, 128), nn.GELU(), nn.Dropout(HEAD_DROPOUT),
        nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_out),
    )


class PointsModel(nn.Module):
    def __init__(self, n_features: int, n_row_query: int, d_model: int, rotation: bool = False,
                 matchup: bool = False):
        super().__init__()
        self.encoder = PlayerEncoder(n_features, d_model)
        self.next_game = mlp(d_model + len(BASIC_QUERY))  # pretraining head
        self.rotation = RotationEncoder(d_model) if rotation else None
        self.matchup = MatchupEncoder(d_model) if matchup else None
        n_head = d_model * (1 + rotation + matchup) + len(BASIC_QUERY) + 1 + n_row_query
        self.head = mlp(n_head)  # fine-tuning head
        # Start the fine-tuning output at exactly zero: in residual mode the model
        # begins as the baseline method; in direct mode, as the average game.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def pretrain_forward(self, x, q):
        """Next-game points (z-score) at every position: x B x L x F, q B x L x Q."""
        h = self.encoder(x)
        return self.next_game(torch.cat([h, q], -1)).squeeze(-1)

    def forward(self, x, length, which, q_basic, q_row, tm=None, op=None):
        """Head output (POINT_SCALE units) per target game.

        x/length: one history per player-run; which: the history each target row uses;
        tm: (teammate features, valid mask) per player-run, if the rotation encoder is on;
        op: (opponent-game features, valid mask) per row, if the matchup encoder is on.
        """
        h = self.encoder(x)
        state = h[torch.arange(len(h)), length - 1]
        last = state[which]
        parts = [last]
        if self.rotation is not None:
            parts.append(self.rotation(*tm, state)[which])
        if self.matchup is not None:
            parts.append(self.matchup(*op, last, q_basic))
        generic = self.next_game(torch.cat([last, q_basic], -1))
        return self.head(torch.cat([*parts, q_basic, generic, q_row], -1)).squeeze(-1)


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
            m = torch.from_numpy(valid[:, 1:])
            pred = model.pretrain_forward(torch.from_numpy(x), torch.from_numpy(q))
            loss = ((pred - torch.from_numpy(y)) ** 2)[m].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * m.sum().item()
            count += m.sum().item()
        rmse = math.sqrt(total / count) * tokens.points_sd
        print(f"    pretrain epoch {epoch + 1}: next-game RMSE {rmse:.2f} pts "
              f"({time.time() - t0:.0f}s)", flush=True)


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

    def groups_in(self, seasons) -> np.ndarray:
        return np.flatnonzero(np.isin(self.group_season, list(seasons)))

    def rows_of(self, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(row indices, index into `groups` for each row)."""
        counts = self.group_start[groups + 1] - self.group_start[groups]
        which = np.repeat(np.arange(len(groups)), counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return self.group_start[groups][which] + offset, which

    def row_query(self, train_groups: np.ndarray) -> np.ndarray:
        """Row features z-scored with training-row statistics, NaN -> 0, plus a missing
        flag for every feature that can be missing (e.g. Vegas lines)."""
        rows, _ = self.rows_of(train_groups)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu = np.nanmean(self.raw_rows[rows], 0)
                sd = np.nanstd(self.raw_rows[rows], 0)
        # Features never observed in training (Vegas before 2022-23) stay at 0 + flag.
        mu, sd = np.nan_to_num(mu), np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        z = (self.raw_rows - mu) / sd
        missing = np.isnan(z)
        z[missing] = 0.0
        return np.column_stack([z, missing[:, self.nan_cols]]).astype(np.float32)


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

    def predict_rows(self, rows, which, x, length, groups):
        d = self.data
        tm = self.rotation.batch(groups) if self.rotation is not None else None
        op = self.matchup.batch(rows) if self.matchup is not None else None
        out = self.model(torch.from_numpy(x), torch.from_numpy(length), torch.from_numpy(which),
                         torch.from_numpy(d.q_basic[rows]), torch.from_numpy(self.q_row[rows]), tm, op)
        base = torch.from_numpy(d.baseline[rows]) if self.target == "residual" else self.offset
        return base + POINT_SCALE * out

    def run(self, groups, rng=None, opt=None, sched=None) -> tuple[np.ndarray, np.ndarray]:
        """Train one epoch (if opt) or predict over player-run `groups`."""
        self.model.train(opt is not None)
        all_rows, all_pred = [], []
        with torch.set_grad_enabled(opt is not None):
            for b in batches(len(groups), rng):
                g = groups[b]
                rows, which = self.data.rows_of(g)
                x, length = self.tokens.gather(self.data.start[g], self.data.end[g])
                pred = self.predict_rows(rows, which, x, length, g)
                if opt is not None:
                    y = torch.from_numpy(self.data.points[rows])
                    loss = ((pred - y) / POINT_SCALE).pow(2).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                all_rows.append(rows)
                all_pred.append(pred.detach().numpy())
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
                matchup=None):
    """Pretrain (unless disabled) and fine-tune on seasons up to last_season."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokens.normalize(last_season)
    train_groups = data.groups_in(seasons_between(TRAIN_START, last_season))
    if args.max_groups:
        train_groups = np.sort(rng.choice(train_groups, min(args.max_groups, len(train_groups)),
                                          replace=False))
    q_row = data.row_query(train_groups)
    model = PointsModel(tokens.features.shape[1], q_row.shape[1], args.d_model,
                        rotation=rotation is not None, matchup=matchup is not None)
    if not args.no_pretrain:
        pretrain(model, tokens, last_season, args.pretrain_epochs, rng)
    trainer = Trainer(model, data, tokens, q_row, args.target, rotation, matchup)
    opt, peak = make_optimizer(model, args.lr, args.encoder_lr_mult)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, peak, total_steps=epochs * len(batches(len(train_groups), None))
    )
    print(f"  fine-tuning on {TRAIN_START}..{last_season}: {len(train_groups)} player-runs",
          flush=True)
    history = []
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
            history.append(v)
            msg += (f"  val RMSE {v['val_rmse']:.3f} (baseline {v['base_rmse']:.3f})"
                    f"  val week MAE {v['val_week']:.3f} (baseline {v['base_week']:.3f})")
        print(f"{msg}  ({time.time() - t0:.0f}s)", flush=True)
    return trainer, history


def variant_label(args) -> str:
    parts = [args.target]
    if args.rotation:
        parts.append("+rotation")
    if args.matchup:
        parts.append("+matchup")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", default="dev", choices=["dev", "final"])
    parser.add_argument("--scoring", default=DEFAULT_SYSTEM, choices=sorted(SYSTEMS))
    parser.add_argument("--target", default="residual", choices=["residual", "direct"],
                        help="residual: correct the best hand-built method; direct: predict points.")
    parser.add_argument("--no-pretrain", action="store_true")
    parser.add_argument("--rotation", action="store_true",
                        help="Add the rotation encoder (attention over current teammates).")
    parser.add_argument("--matchup", action="store_true",
                        help="Add the matchup encoder (attention over the opponent's recent games).")
    parser.add_argument("--encoder-lr-mult", type=float, default=1.0,
                        help="Encoder learning rate as a multiple of --lr (0 = frozen).")
    parser.add_argument("--lr", type=float, default=FINETUNE_LR)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"Fine-tuning epochs (dev default {DEV_EPOCHS}; required for final).")
    parser.add_argument("--pretrain-epochs", type=int, default=PRETRAIN_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-groups", type=int, default=None,
                        help="Subsample training player-runs (smoke tests).")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    label = variant_label(args)
    print(f"Variant: {label}   seeds {args.seeds}", flush=True)

    system = get_scoring_system(args.scoring)
    last_needed = DEV_VAL_SEASON if args.stage == "dev" else max(FINAL_TEST_SEASONS)
    print("Loading game tokens")
    tokens = Tokens(last_needed, system)
    print("Loading daily rows (from gbm_model.py's cache)")
    df = load_dataset(seasons_between(TRAIN_START, last_needed), args.scoring,
                      rebuild=False, daily=True).reset_index(drop=True)
    data = RowData(df, tokens)
    rotation = Rotation(tokens, data) if args.rotation else None
    matchup = Matchup(tokens, data, df) if args.matchup else None

    if args.stage == "dev":
        epochs = args.epochs or DEV_EPOCHS
        train_last = previous_season(DEV_VAL_SEASON)
        val_groups = data.groups_in([DEV_VAL_SEASON])
        if args.max_groups:
            val_groups = val_groups[:: max(len(val_groups) // args.max_groups, 1)]
        histories = []
        for seed in args.seeds:
            print(f"\nRun {label}, seed {seed}: train ..{train_last}, validate {DEV_VAL_SEASON}",
                  flush=True)
            _, h = train_model(args, seed, tokens, data, train_last, epochs, val_groups, rotation,
                                 matchup)
            histories.append(h)
        print(f"\nDev summary: {label}  (validation {DEV_VAL_SEASON}, mean over seeds {args.seeds})")
        print("  epoch   val RMSE   val week MAE   vs baseline week MAE")
        for e in range(epochs):
            rm = np.mean([h[e]["val_rmse"] for h in histories])
            wk = [h[e]["val_week"] for h in histories]
            base = histories[0][e]["base_week"]
            spread = f" (seeds {min(wk) - base:+.3f}..{max(wk) - base:+.3f})" if len(wk) > 1 else ""
            print(f"  {e + 1:5d}   {rm:8.3f}   {np.mean(wk):12.3f}   {np.mean(wk) - base:+.3f}{spread}")
        return

    if args.epochs is None:
        parser.error("--stage final needs --epochs (chosen in --stage dev)")
    df["nn"] = np.nan
    for test in FINAL_TEST_SEASONS:
        last = previous_season(test)
        test_groups = data.groups_in([test])
        preds = []
        for seed in args.seeds:
            print(f"\nTest season {test}, seed {seed}: train ..{last}", flush=True)
            trainer, _ = train_model(args, seed, tokens, data, last, args.epochs, rotation=rotation,
                                        matchup=matchup)
            rows, pred = trainer.run(test_groups)
            order = np.argsort(rows)
            preds.append(pred[order])
            rows = rows[order]
        df.loc[rows, "nn"] = np.mean(preds, axis=0)  # average over seeds

    test_df = df[df["season"].isin(FINAL_TEST_SEASONS)]
    models = {"nn": f"transformer ({label}, {args.epochs} ep, {len(args.seeds)} seed(s))"}
    gbm_cache = CACHE_DIR / f"gbm_preds_{args.scoring}_daily.pkl"
    if gbm_cache.exists():
        test_df = test_df.merge(pd.read_pickle(gbm_cache), on=["season", "run", "pid", "day"],
                                how="left")
        if test_df["gbm"].notna().all():
            models["gbm"] = "lightgbm (direct)"
            test_df["avg"] = (test_df["nn"] + test_df["gbm"]) / 2
            models["avg"] = "transformer + lightgbm average"
        else:
            test_df = test_df.drop(columns="gbm")
    report(test_df, models)
    test_df[["season", "run", "pid", "day", "nn"]].to_pickle(
        CACHE_DIR / f"nn_preds_{args.scoring}_final.pkl"
    )


if __name__ == "__main__":
    main()
