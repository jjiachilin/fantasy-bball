"""Gradient-boosted (LightGBM) model of per-game fantasy points, backtested walk-forward.

A headroom check: can a learned model beat the best hand-built method in scoring.py?
It uses the same samples and no-hindsight rules as backtest.py:

- Daily protocol (default): every day of each Monday-Sunday week is a run day. Each
  player with >= MIN_PRIOR_GAMES earlier games gets features from games before the run
  day only (plus last season), and one row per game he plays from the run day through
  Sunday, with "days ahead" as a feature. Vegas lines are only visible 0-1 days ahead.
  The target is that game's fantasy points; the rest-of-week prediction is the sum.
  (--protocol weekly runs Mondays only, as before.)
- Walk-forward: each test season's model is trained only on earlier seasons (back to
  TRAIN_START), with the last training season held out for early stopping.
- The baseline is the best hand-built method, computed on the identical rows, so the
  paired bootstrap compares like with like.

Two modes:
  direct    LightGBM predicts points from the features (the baseline is one feature).
  residual  LightGBM starts from the baseline prediction and learns corrections.

    python gbm_model.py
    python gbm_model.py --mode residual --scoring yahoo_default
    python gbm_model.py --rebuild          # recompute the cached feature table
    python gbm_model.py --save-live        # train on every season, save for optimize_lineup.py
"""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest import (
    BOOTSTRAP_RESAMPLES,
    CACHE_DIR,
    DEFAULT_SEASONS,
    EXPERIENCE_BUCKETS,
    HORIZON_BUCKETS,
    MIN_PRIOR_GAMES,
    TOP_STREAMERS,
    VEGAS_MAX_HORIZON,
    build_game_logs,
    build_team_index,
    league_rate,
    load_positions,
    load_season_box_scores,
    paired_bootstrap,
    previous_season,
    summarize,
    team_lines,
    teammates_out_inputs,
    weekly_windows,
)
from fantasy_points import DEFAULT_SYSTEM, SYSTEMS, get_scoring_system
from scoring import Context, TeammatesOutModel, fit_game_adjustments, get_method, projected_minutes

BASELINE_METHOD = "ewma min h=5 prior=last season k=250"
BASELINE_LABEL = BASELINE_METHOD + " +opp"
TRAIN_START = "2015-16"
POOL_SIZE = 130
MISSED_WINDOW = 5  # recent team games checked for the player's absence
RAW_TEAMMATE_MODEL = TeammatesOutModel(beta=1.0, same_position=0.0)

PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 0,
}
MAX_ROUNDS = 3000
EARLY_STOPPING = 100

KEY_COLS = ["season", "week", "run", "pid", "day", "group", "bucket", "points", "baseline"]


def seasons_between(first: str, last: str) -> list[str]:
    out, s = [], last
    while s >= first:
        out.append(s)
        s = previous_season(s)
    return out[::-1]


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


def team_game_days(rosters) -> dict[str, list[int]]:
    """Team -> sorted days it played, from build_team_index's rosters."""
    team_days: dict[str, list[int]] = defaultdict(list)
    for team, day in rosters:
        team_days[team].append(day)
    for days in team_days.values():
        days.sort()
    return team_days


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


def build_season_rows(season: str, system, positions: dict[int, str], daily: bool) -> list[dict]:
    box = load_season_box_scores(season)
    lines_cache = CACHE_DIR / f"vegas_lines_{season}.csv"
    lines = team_lines(pd.read_csv(lines_cache)) if lines_cache.exists() else {}
    logs = build_game_logs(box, system, lines)
    try:
        prior_logs = build_game_logs(load_season_box_scores(previous_season(season)), system)
    except Exception:
        prior_logs = {}
    index = build_team_index(box)
    rosters, team_of = index
    home = {
        (int(p), d.date().toordinal()): "vs." in m
        for p, d, m in zip(box["PLAYER_ID"], box["GAME_DATE"], box["MATCHUP"])
    }
    team_days = team_game_days(rosters)

    prior_rate = league_rate(prior_logs.values())
    rows = []
    run_days = [
        (week_idx, run, end)
        for week_idx, (start, end) in enumerate(weekly_windows(logs))
        for run in (range(start, end + 1) if daily else [start])
    ]
    for week_idx, run, end in run_days:
        before, rate, adjustments, tm_inputs = run_day_state(
            logs, prior_logs, run, index, positions, prior_rate
        )

        week = []
        for pid, games in logs.items():
            prior = before[pid]
            target = [g for g in games if run <= g.day <= end]
            if len(prior) >= MIN_PRIOR_GAMES and target:
                week.append((sum(g.points for g in prior) / len(prior), pid, prior, target))
        week.sort(key=lambda w: w[0], reverse=True)

        for rank, (_, pid, prior, target) in enumerate(week):
            feats = run_features(
                pid, prior, prior_logs.get(pid), run, team_of[(pid, prior[-1].day)],
                team_days, rosters, tm_inputs.get(pid), rate, positions.get(pid),
            )
            totals = [g.team_total for g in prior if g.team_total]
            usual_total = sum(totals) / len(totals) if totals else math.nan
            group = "roster-caliber" if rank < POOL_SIZE else "streaming pool"
            bucket = next(b for lo, hi, b in EXPERIENCE_BUCKETS if lo <= len(prior) <= hi)
            for g in target:
                opp = adjustments.factor(g, True, False)
                rows.append({
                    "season": season, "week": week_idx, "run": run, "pid": pid, "day": g.day,
                    "group": group, "bucket": bucket, "points": g.points,
                    "baseline": feats["baseline_pg"] * opp,
                    **feats,
                    "week_of_season": week_idx,
                    **game_features(g, run, home.get((pid, g.day), False), opp, usual_total),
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


# Season-level features let the model learn "this season scores high/low", which
# doesn't carry over (2023-24 over-predicted by ~+2.7 pts/week with them in).
SEASON_LEVEL_FEATURES = ["league_ppm", "week_of_season"]


def feature_columns(df: pd.DataFrame, drop: list[str]) -> list[str]:
    return [c for c in df.columns if c not in KEY_COLS and c not in drop and c != "gbm"]


def fit_model(train: pd.DataFrame, mode: str, feats: list[str]) -> lgb.Booster:
    """Pick the number of trees by early stopping on the last season in `train`, then
    refit on all of `train`."""
    val_season = train["season"].max()
    fit, val = train[train["season"] < val_season], train[train["season"] == val_season]

    def dataset(part, ref=None):
        init = part["baseline"].to_numpy() if mode == "residual" else None
        return lgb.Dataset(part[feats], part["points"], init_score=init, reference=ref)

    dfit = dataset(fit)
    model = lgb.train(
        PARAMS, dfit, MAX_ROUNDS, valid_sets=[dataset(val, dfit)],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    # Refit on every training season, including the validation one.
    return lgb.train(PARAMS, dataset(train), model.best_iteration)


def fit_and_predict(
    df: pd.DataFrame, test_season: str, mode: str, drop: list[str]
) -> tuple[np.ndarray, lgb.Booster]:
    feats = feature_columns(df, drop)
    model = fit_model(df[df["season"] < test_season], mode, feats)
    test = df[df["season"] == test_season]
    pred = model.predict(test[feats])
    if mode == "residual":
        pred = pred + test["baseline"].to_numpy()
    return pred, model


def live_model_path(scoring: str):
    return CACHE_DIR / f"gbm_live_{scoring}.txt"


def train_live_model(df: pd.DataFrame, scoring: str, mode: str, drop: list[str]) -> None:
    """Train on every season in `df` and save it for the live optimizer (live_gbm.py).

    Same recipe as the walk-forward models: pick the number of trees by early stopping
    on the last season, then refit on all seasons.
    """
    last = df["season"].max()
    model = fit_model(df, mode, feature_columns(df, drop))
    path = live_model_path(scoring)
    model.save_model(str(path))
    meta = {"mode": mode, "scoring": scoring, "seasons": [df["season"].min(), last],
            "trees": model.current_iteration(), "dropped": drop}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"Saved live model ({meta['trees']} trees, trained {meta['seasons'][0]}..{last}) "
          f"to {path}")


def report(df: pd.DataFrame, models: dict[str, str]) -> None:
    """Compare prediction columns (column -> label) with the baseline on the same rows."""
    names = {"baseline": BASELINE_LABEL, **models}
    cols = list(names)
    keys = ["season", "week", "run", "pid"]
    df = df.sort_values([*keys, "day"])
    runs = df.groupby([*keys, "group", "bucket"], as_index=False, sort=False)[
        ["points", *cols]
    ].sum()
    runs["n"] = df.groupby(keys, sort=False).size().to_numpy()
    nxt = df.groupby(keys, sort=False).head(1)

    def bootstrap(frame: pd.DataFrame) -> dict:
        week_abs = {}
        for c, n in names.items():
            e = (frame[c] - frame["points"]).abs()
            week_abs[n] = e.groupby([frame["season"], frame["week"]]).sum().to_dict()
        counts = frame.groupby(["season", "week"]).size().to_dict()
        return paired_bootstrap(week_abs, counts, BASELINE_LABEL, np.random.default_rng(0))

    boot, boot_next = bootstrap(runs), bootstrap(nxt)

    pool = runs[runs["group"] == "streaming pool"].copy()
    pool["actual_pg"] = pool["points"] / pool["n"]
    top = {}
    for c, n in names.items():
        pool["pred_pg"] = pool[c] / pool["n"]
        picks = pool.sort_values("pred_pg", ascending=False).groupby(["season", "week", "run"]).head(
            TOP_STREAMERS
        )
        top[n] = picks.groupby(["season", "week", "run"])["actual_pg"].mean().mean()

    def vs(b: dict, n: str) -> str:
        if n == BASELINE_LABEL:
            return "(baseline)"
        d, lo, hi = b[n]
        return f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]{'*' if lo > 0 or hi < 0 else ' '}"

    w = max(len(n) for n in names.values())
    print(f"\nPlayer-run samples: {len(runs)}   (bootstrap: {BOOTSTRAP_RESAMPLES} week resamples)")
    print(f"  {'method':<{w}} {'rest-of-week':>12} {'bias':>6} {'vs baseline':>26}"
          f" {'next game':>10} {'vs baseline':>26} {'top-10':>7}")
    for c, n in names.items():
        e = runs[c] - runs["points"]
        ne = (nxt[c] - nxt["points"]).abs().mean()
        print(f"  {n:<{w}} {e.abs().mean():12.2f} {e.mean():+6.2f} {vs(boot, n):>26}"
              f" {ne:10.2f} {vs(boot_next, n):>26} {top[n]:7.2f}")

    df = df.assign(horizon=[
        next(b for lo, hi, b in HORIZON_BUCKETS if lo <= h <= hi) for h in df["days_ahead"]
    ])
    for frame, col, title in (
        (df, "horizon", "Single games by days ahead (per-game MAE / bias)"),
        (runs, "group", "By player group (rest-of-week MAE / bias)"),
        (runs, "bucket", "By games played before the run (rest-of-week MAE / bias)"),
        (runs, "season", "By season (rest-of-week MAE / bias)"),
    ):
        print(f"\n{title}")
        values = sorted(frame[col].unique())
        print(f"  {'method':<{w}}" + "".join(f"{v:>18}" for v in values))
        for c, n in names.items():
            cells = []
            for v in values:
                part = frame[frame[col] == v]
                e = part[c] - part["points"]
                cells.append(f"{e.abs().mean():10.2f} / {e.mean():+5.2f}")
            print(f"  {n:<{w}}" + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scoring", default=DEFAULT_SYSTEM, choices=sorted(SYSTEMS))
    parser.add_argument("--mode", default="direct", choices=["direct", "residual"])
    parser.add_argument("--test-seasons", nargs="+", default=DEFAULT_SEASONS)
    parser.add_argument("--rebuild", action="store_true", help="Recompute the feature table.")
    parser.add_argument("--protocol", default="daily", choices=["daily", "weekly"])
    parser.add_argument(
        "--drop", nargs="*", default=SEASON_LEVEL_FEATURES, metavar="FEATURE",
        help="Features to leave out (default: the season-level ones, which hurt).",
    )
    parser.add_argument(
        "--save-live", action="store_true",
        help="Skip the backtest; train on every season through the last test season and "
             "save the model that optimize_lineup.py uses.",
    )
    args = parser.parse_args()

    seasons = seasons_between(TRAIN_START, max(args.test_seasons))
    print(f"Building features for {seasons[0]}..{seasons[-1]} (cached after first run)")
    df = load_dataset(seasons, args.scoring, args.rebuild, args.protocol == "daily")
    df = df.reset_index(drop=True)
    if args.save_live:
        train_live_model(df, args.scoring, args.mode, args.drop)
        return

    df["gbm"] = np.nan
    importance = defaultdict(float)
    for s in args.test_seasons:
        pred, model = fit_and_predict(df, s, args.mode, args.drop)
        df.loc[df["season"] == s, "gbm"] = pred
        for f, v in zip(model.feature_name(), model.feature_importance("gain")):
            importance[f] += v
        print(f"  {s}: trained on {TRAIN_START}..{previous_season(s)}, "
              f"{model.current_iteration()} trees")

    label = f"lightgbm ({args.mode}{', no ' + '/'.join(args.drop) if args.drop else ''})"
    test = df[df["season"].isin(args.test_seasons)]
    report(test, {"gbm": label})
    test[["season", "run", "pid", "day", "gbm"]].to_pickle(
        CACHE_DIR / f"gbm_preds_{args.scoring}_{args.protocol}.pkl"
    )
    total = sum(importance.values())
    print("\nFeature importance (share of total gain)")
    for f, v in sorted(importance.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {f:<20} {v / total:6.1%}")


if __name__ == "__main__":
    main()
