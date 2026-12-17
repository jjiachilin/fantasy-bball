"""Backtest any prediction method in predictor/ on past NBA seasons. The one evaluation
script: formulas, LightGBM and the transformer are all scored here, on identical rows.

League-agnostic: game logs come from public NBA box scores (stats.nba.com via
nba_api), and fantasy points are computed with a swappable rule set from
sources/fantasy_points.py. No ESPN login needed.

Protocol (see the README's "Backtesting Methodology"): every day of each Monday-Sunday
week is a run day (--protocol weekly: Mondays only). On each run day, every method
predicts each player's remaining games through Sunday using ONLY games played before
that day (plus earlier seasons). Only games the player actually played are scored, and
only players with >= MIN_PRIOR_GAMES earlier games this season count. The rows are
built once (predictor/features.py) and every method predicts the same rows.

Walk-forward: for each test season in order, learned methods are trained on earlier
seasons only (TRAIN_START onward), then predict the season. Fine-tuned transformers are
cached in data/checkpoints/, so re-running is quick.

Metrics: rest-of-week MAE (error of each player-run's summed prediction; drives
add/drop), next-game MAE (drives start/sit), paired bootstrap over weeks vs --baseline,
Spearman rank correlation per run, and top-10: actual points per game of each method's
10 best-predicted streaming-pool players per run (the pool = everyone below the top
--pool-size by average so far, where add/drops happen).

    python -m evaluation.backtest                         # the README results table
    python -m evaluation.backtest --seasons 2022-23 --methods transformer "transformer tm-positions"
    python -m evaluation.backtest --methods "season avg" "shrink n=5 f=0.15" --baseline "season avg"
    python -m evaluation.backtest --all-formulas --adjust "ewma min h=5 prior=last season k=250"
    python -m evaluation.backtest --scoring yahoo_default --methods lgbm
"""

import argparse
from datetime import date
import math

import numpy as np
import pandas as pd

from predictor import get_predictor
from predictor.base import MeanPredictor
from predictor.features import (
    BASELINE_LABEL,
    EXPERIENCE_BUCKETS,
    HORIZON_BUCKETS,
    POOL_SIZE,
    Dataset,
)
from predictor.formulas import DEFAULT_METHOD, METHODS, adjusted_names
from sources.fantasy_points import DEFAULT_SYSTEM, SYSTEMS, get_scoring_system
from sources.nba import CACHE_DIR

DEV_SEASON = "2022-23"  # choose designs here; never tune on the test seasons
TEST_SEASONS = ["2023-24", "2024-25", "2025-26"]
BOOTSTRAP_RESAMPLES = 2000
TOP_STREAMERS = 10
MIN_RANK_PLAYERS = 10
FRESH_ABSENCE_MINUTES = 8.0  # unabsorbed vacated minutes that mark a "teammate out" run
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MAX_TABLE_METHODS = 12

# The README "Results" table.
DEFAULT_METHODS = [
    "transformer",
    "mean(transformer; lgbm)",
    "lgbm",
    BASELINE_LABEL,
    "ewma min h=5 prior=last season k=250 +opp+tm b=0.25 pos=0",
    "ewma min h=5 prior=last season k=250 +opp+vegas a=0.5 bo=0.01",
    DEFAULT_METHOD,
]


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


# --- Collecting predictions -------------------------------------------------------------


def eval_frame(data: Dataset, season: str, pool_size: int) -> pd.DataFrame:
    """Per-game rows of a season with the columns the report slices by."""
    rows = data.season_rows(season)
    frame = rows[["season", "week", "run", "pid", "day", "points", "bucket", "days_ahead"]].copy()
    first = ~frame.duplicated(["run", "pid"])
    # Rows are in rank order (best average so far first) within each run day.
    rank = first.groupby(frame["run"]).cumsum() - 1
    frame["group"] = np.where(rank < pool_size, "roster-caliber", "streaming pool")
    frame["teammate"] = np.where(rows["tm_vacated_min"] >= FRESH_ABSENCE_MINUTES,
                                 "teammate out", "no teammate out")
    frame["run_day"] = ["run " + WEEKDAYS[date.fromordinal(int(r)).weekday()]
                        for r in frame["run"]]
    frame["horizon"] = [next(b for lo, hi, b in HORIZON_BUCKETS if lo <= h <= hi)
                        for h in frame["days_ahead"]]
    return frame


def collect(data: Dataset, seasons: list[str], names: list[str], pool_size: int) -> pd.DataFrame:
    """Walk forward through `seasons`: fit each method on earlier seasons, predict."""
    cache: dict = {}
    preds = {n: get_predictor(n, cache) for n in names}
    leaves = {p.name: p for p in cache.values() if not isinstance(p, MeanPredictor)}
    bases = [b for p in leaves.values() for b in p.formula_bases()]
    frames = []
    for season in seasons:
        print(f"\n{season}", flush=True)
        if bases:
            data.formula_columns(season, bases)  # every formula in one pass
        values = {}
        for name, p in leaves.items():
            p.fit(data, season)
            values[name] = p.predict(data, season)
        frame = eval_frame(data, season, pool_size)
        for name, p in preds.items():
            v = (np.mean([values[q.name] for q in p.parts], axis=0)
                 if isinstance(p, MeanPredictor) else values[name])
            if len(v) != len(frame) or not np.isfinite(v).all():
                raise ValueError(f"{name}: bad predictions for {season}")
            frame[name] = v
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# --- Report -----------------------------------------------------------------------------


def _vs(b: dict, name: str, baseline: str) -> str:
    if name == baseline:
        return "(baseline)"
    d, lo, hi = b[name]
    return f"{d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]{'*' if lo > 0 or hi < 0 else ' '}"


def report(df: pd.DataFrame, names: list[str], baseline: str, daily: bool) -> dict:
    """Print every metric for prediction columns `names` on the same rows; return the
    summary per method."""
    keys = ["season", "week", "run", "pid"]
    df = df.sort_values([*keys, "day"], kind="stable")
    runs = df.groupby(keys, sort=False).agg(
        points=("points", "sum"), n=("points", "size"), group=("group", "first"),
        bucket=("bucket", "first"), teammate=("teammate", "first"), run_day=("run_day", "first"),
    )
    runs[names] = df.groupby(keys, sort=False)[names].sum()
    runs = runs.reset_index()
    nxt = df.groupby(keys, sort=False).head(1)

    def bootstrap(frame: pd.DataFrame) -> dict:
        week_abs = {}
        for n in names:
            e = (frame[n] - frame["points"]).abs()
            week_abs[n] = e.groupby([frame["season"], frame["week"]]).sum().to_dict()
        counts = frame.groupby(["season", "week"]).size().to_dict()
        return paired_bootstrap(week_abs, counts, baseline, np.random.default_rng(0))

    boot, boot_next = bootstrap(runs), bootstrap(nxt)

    # Per run day: Spearman correlation of predicted vs actual points per game, and the
    # actual points per game of the top-10 predicted streaming-pool players.
    run_key = ["season", "week", "run"]
    actual_pg = runs["points"] / runs["n"]
    rank_corr, top = {}, {}
    for n in names:
        pred_pg = runs[n] / runs["n"]
        frame = pd.DataFrame({"a": actual_pg, "p": pred_pg, **{k: runs[k] for k in run_key}})
        g = frame.groupby(run_key)
        ra, rp = g["a"].rank(), g["p"].rank()
        ok = g["a"].transform("size") >= MIN_RANK_PLAYERS
        tmp = pd.DataFrame({"ra": ra, "rp": rp, **{k: runs[k] for k in run_key}})[ok]
        rank_corr[n] = tmp.groupby(run_key)[["ra", "rp"]].corr().xs("ra", level=-1)["rp"].mean()
        pool = frame[runs["group"] == "streaming pool"]
        big = pool.groupby(run_key)["a"].transform("size") >= TOP_STREAMERS
        picks = pool[big].sort_values("p", ascending=False, kind="stable").groupby(run_key).head(
            TOP_STREAMERS)
        top[n] = picks.groupby(run_key)["a"].mean().mean()

    summary = {}
    w = max(len(n) for n in names)
    print(f"\nPlayer-run samples: {len(runs)} ({runs.groupby(['season', 'week']).ngroups} weeks"
          f"{', 7 run days each' if daily else ''}; bootstrap: {BOOTSTRAP_RESAMPLES} week "
          "resamples)\n")
    print("Rest-of-week = error in each player's total over his remaining games that week")
    print("  (drives add/drop). Next game = error on his very next game (drives start/sit).")
    print(f"vs baseline = MAE difference from '{baseline}' with 95% CI; * = CI excludes 0.")
    print(f"rank = Spearman correlation per run. top-10 = actual pts/game of the method's top "
          f"{TOP_STREAMERS} streaming-pool picks per run (higher is better).")
    order = sorted(names, key=lambda n: (runs[n] - runs["points"]).abs().mean())
    print(f"  {'method':<{w}} {'rest-of-week':>12} {'bias':>6} {'vs baseline':>26}"
          f" {'next game':>10} {'vs baseline':>26} {'rank':>6} {'top-10':>7}")
    for n in order:
        e = runs[n] - runs["points"]
        ne = (nxt[n] - nxt["points"]).abs().mean()
        summary[n] = {"mae": e.abs().mean(), "bias": e.mean(), "vs": boot[n], "next": ne,
                      "rank": rank_corr[n], "top10": top[n]}
        print(f"  {n:<{w}} {e.abs().mean():12.2f} {e.mean():+6.2f} {_vs(boot, n, baseline):>26}"
              f" {ne:10.2f} {_vs(boot_next, n, baseline):>26} {rank_corr[n]:6.3f} {top[n]:7.2f}")

    shown = order if len(order) <= MAX_TABLE_METHODS else list(dict.fromkeys(
        [baseline, *order[: MAX_TABLE_METHODS - 1]]))
    tables = [(df, "horizon", "Single games by days ahead (per-game MAE / bias)")]
    if daily:
        tables.append((runs, "run_day", "By run day (rest-of-week MAE / bias)"))
    tables += [
        (runs, "group", "By player group (rest-of-week MAE / bias)"),
        (runs, "bucket", "By games played before the run (rest-of-week MAE / bias)"),
        (runs, "teammate", f"By whether a teammate was known out (>= {FRESH_ABSENCE_MINUTES:g} "
                           "unabsorbed min; rest-of-week MAE / bias)"),
        (runs, "season", "By season (rest-of-week MAE / bias)"),
    ]
    sort_keys = {"run_day": lambda v: WEEKDAYS.index(v[4:]),
                 "bucket": lambda v: [b for *_, b in EXPERIENCE_BUCKETS].index(v)}
    for frame, col, title in tables:
        values = sorted(frame[col].unique(), key=sort_keys.get(col))
        counts = frame[col].value_counts()
        print(f"\n{title}  [" + ", ".join(f"{v}: {counts[v]}" for v in values) + "]")
        print(f"  {'method':<{w}}" + "".join(f"{v:>18}" for v in values))
        for n in shown:
            cells = []
            for v in values:
                part = frame[frame[col] == v]
                e = part[n] - part["points"]
                cells.append(f"{e.abs().mean():10.2f} / {e.mean():+5.2f}")
            print(f"  {n:<{w}}" + "".join(cells))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", nargs="+", default=TEST_SEASONS,
                        help=f"Test seasons (default: {' '.join(TEST_SEASONS)}; the dev "
                             f"season for choosing designs is {DEV_SEASON}).")
    parser.add_argument("--scoring", default=DEFAULT_SYSTEM, choices=sorted(SYSTEMS),
                        help=f"Fantasy point rules (default: {DEFAULT_SYSTEM}).")
    parser.add_argument("--methods", nargs="+", default=None, metavar="NAME",
                        help="Methods to compare, by name (see predictor/__init__.py). Default: "
                             "the README results table.")
    parser.add_argument("--all-formulas", action="store_true",
                        help="Also compare every hand-built formula in predictor/formulas.py.")
    parser.add_argument("--adjust", nargs="*", default=[], metavar="NAME",
                        help="Formulas to also test with every adjustment (+opp, +b2b, +tm "
                             "..., +vegas ...).")
    parser.add_argument("--baseline", default=BASELINE_LABEL,
                        help=f"Method the others are compared against (default: {BASELINE_LABEL}).")
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE,
                        help=f"Players per run day counted as roster-caliber (default {POOL_SIZE} "
                             "= 10 teams x 13).")
    parser.add_argument("--protocol", default="daily", choices=["daily", "weekly"],
                        help="daily: run every day, predicting the rest of the week (matches "
                             "running the optimizer daily). weekly: Mondays only.")
    parser.add_argument("--no-vegas", action="store_true",
                        help="Don't fetch missing Vegas lines (cached ones are still used).")
    parser.add_argument("--rebuild", action="store_true", help="Recompute the cached rows.")
    parser.add_argument("--save", metavar="PATH",
                        help="Save every method's per-game predictions (pickle) for later "
                             "comparisons.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "cuda"],
                        help="Transformer device: cpu (default), auto (GPU when available), or "
                             "cuda (GPU required).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = list(args.methods or DEFAULT_METHODS)
    if args.all_formulas:
        names += list(METHODS)
    for base in args.adjust:
        names += [base, *adjusted_names(base)]
    names = list(dict.fromkeys([*names, args.baseline]))
    if any(n.split()[0] == "transformer" for n in names):
        from predictor.transformer import set_device
        set_device(args.device)
    daily = args.protocol == "daily"
    system = get_scoring_system(args.scoring)
    print(f"Scoring: {system.name} ({system.description})")
    print(f"Protocol: {args.protocol} "
          f"({'a run every day, predicting the rest of the week' if daily else 'Mondays only'})")

    data = Dataset(max(args.seasons), args.scoring, daily, args.rebuild, vegas=not args.no_vegas)
    df = collect(data, sorted(args.seasons), names, args.pool_size)
    report(df, names, args.baseline, daily)
    if args.save:
        df.to_pickle(args.save)
        print(f"\nSaved per-game predictions to {args.save}")


if __name__ == "__main__":
    main()
