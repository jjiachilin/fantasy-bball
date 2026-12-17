import argparse
from datetime import date, timedelta
import os
import sys
from sources.espn import (
    build_milp_candidate_pool,
    build_roster_inputs,
    connect_league,
    fetch_current_matchup,
    fetch_nba_schedule_by_date,
    safe_fetch_game_logs,
    safe_predict_game_points,
)
from predictor import load_live
from predictor.formulas import DEFAULT_METHOD
from optimizer.optimizer import (
    attribute_move_gains,
    projection_variance,
    solve_weekly_milp,
    win_probability,
)


def remaining_matchup_dates(
    today: date | None = None, skip_today: bool = False
) -> list[date]:
    """Return dates from `today` (or tomorrow) through Sunday of the current matchup week."""
    start = (today or date.today()) + timedelta(days=1 if skip_today else 0)
    days_until_sunday = 6 - start.weekday()
    if days_until_sunday < 0:
        return []
    return [start + timedelta(days=i) for i in range(days_until_sunday + 1)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Provably optimal weekly fantasy basketball streaming optimizer.")
    )
    parser.add_argument(
        "-a",
        "--acquisitions",
        type=int,
        default=int(os.environ.get("ACQUISITIONS_LEFT", "4")),
        help="Remaining weekly acquisitions available (default: ACQUISITIONS_LEFT env or 4).",
    )
    parser.add_argument(
        "-p",
        "--protect",
        nargs="+",
        default=[],
        metavar="PLAYER",
        help='Player names to protect from dropping (e.g., -p "Nikola Jokić" "Luka Dončić").',
    )
    parser.add_argument(
        "--skip-today",
        action="store_true",
        help="Start optimization from tomorrow (useful after today's first NBA tip-off).",
    )
    parser.add_argument(
        "--fa-pool-size",
        type=int,
        default=50,
        help="Number of top free agents in the MILP candidate pool (default: 50).",
    )
    parser.add_argument(
        "--predictor",
        choices=["lgbm", "transformer", "handbuilt"],
        default="transformer",
        help="How to project points: the transformer with rotation and matchup encoders "
        "(default; best in the backtest), the LightGBM model, or the hand-built method "
        "DEFAULT_METHOD in predictor/formulas.py. Train a model with `python -m "
        "training.train_live --method transformer` (or lgbm).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "auto", "cuda"],
        help="Transformer device: cpu (default), auto (GPU when available), or cuda "
        "(GPU required).",
    )
    return parser.parse_args()


def load_predictor(kind: str, espn_year: int):
    """The LightGBM or transformer predictor, or None (hand-built method) if asked for or
    unavailable."""
    if kind == "handbuilt":
        print(f"Predictor: {DEFAULT_METHOD} (hand-built)")
        return None
    name = {"lgbm": "LightGBM", "transformer": "Transformer"}[kind]
    try:
        predictor = load_live(kind, espn_year)
        if kind == "transformer":
            name += f" ({predictor.label}, {len(predictor.models)} seed(s))"
            if not (predictor.rotation and predictor.matchup):
                print("Warning: the saved transformer has no rotation/matchup encoders; "
                      "retrain it with `python -m training.train_live --method transformer`.")
    except Exception as exc:
        print(f"Warning: {name} predictor unavailable ({exc}); using {DEFAULT_METHOD}.")
        return None
    print(f"Predictor: {name} (falls back to the hand-built method for unmatched players)")
    return predictor


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # player names (Jokić) on Windows consoles
    args = parse_args()
    if args.acquisitions < 0:
        raise ValueError("--acquisitions must be 0 or greater.")

    env_protected = {
        name.strip()
        for name in os.environ.get("PROTECTED_PLAYERS", "").split(",")
        if name.strip()
    }
    protected_players = env_protected | {name.strip() for name in args.protect}

    league = connect_league()
    team_id = int(os.environ["ESPN_TEAM_ID"])
    dates = remaining_matchup_dates(skip_today=args.skip_today)

    if not dates:
        print("No remaining matchup dates left to optimize.")
        raise SystemExit(0)

    league_slots = [
        "PG",
        "SG",
        "SF",
        "PF",
        "C",
        "G",
        "F",
        "UTIL_1",
        "UTIL_2",
        "UTIL_3",
    ]

    schedule_by_date = fetch_nba_schedule_by_date(dates)
    if args.predictor == "transformer":
        from predictor.transformer import set_device
        set_device(args.device)
    predictor = load_predictor(args.predictor, int(league.year))
    players = build_milp_candidate_pool(
        league=league,
        schedule_by_date=schedule_by_date,
        team_id=team_id,
        matchup_dates=dates,
        fa_fetch_size=150,
        top_fa_candidates=args.fa_pool_size,
        undroppable_names=protected_players,
        predictor=predictor,
    )

    active_roster_size = sum(1 for p in players if p.is_on_initial_roster)

    baseline = solve_weekly_milp(
        players=players,
        matchup_dates=dates,
        lineup_slots=league_slots,
        max_roster_size=active_roster_size,
        acquisitions_cap=0,
    )
    optimal = solve_weekly_milp(
        players=players,
        matchup_dates=dates,
        lineup_slots=league_slots,
        max_roster_size=active_roster_size,
        acquisitions_cap=args.acquisitions,
    )

    attribute_move_gains(
        result=optimal,
        players=players,
        matchup_dates=dates,
        lineup_slots=league_slots,
        max_roster_size=active_roster_size,
        baseline_points=baseline.optimal_total_points,
    )

    gain = round(optimal.optimal_total_points - baseline.optimal_total_points, 2)
    print(f"Remaining window: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print(f"Acquisitions cap: {args.acquisitions}")
    if protected_players:
        print(
            f"Protected players: {', '.join(sorted(protected_queries_or_list := protected_players))}"
        )
    print(f"Baseline projected points: {baseline.optimal_total_points}")
    print(f"Optimal projected points:  {optimal.optimal_total_points} (+{gain} pts)")
    print("\nProvably Optimal Weekly Moves:")
    if not optimal.moves:
        print("  No beneficial moves found within your acquisition cap.")
    for move in optimal.moves:
        gain_str = f"{move.points_gained:+.2f} pts" if move.points_gained is not None else "n/a"
        print(f"  {move.day}: ADD {move.adds} | DROP {move.drops}  ->  {gain_str}")

    print("\nMatchup Outlook:")
    matchup = fetch_current_matchup(league, team_id)
    if matchup is None:
        print("  Not available (bye week, or league isn't head-to-head points).")
    else:
        my_score, opp_team, opp_score = matchup
        opp_logs = safe_fetch_game_logs(league, [p.playerId for p in opp_team.roster])
        opp_players = build_roster_inputs(
            opp_team,
            dates,
            schedule_by_date,
            game_logs=opp_logs,
            as_of=int(league.scoringPeriodId),
            game_points=safe_predict_game_points(
                predictor, list(opp_team.roster), opp_logs, dates
            ),
        )
        opp_projection = solve_weekly_milp(
            players=opp_players,
            matchup_dates=dates,
            lineup_slots=league_slots,
            max_roster_size=len(opp_players),
            acquisitions_cap=0,
        )
        opp_remaining = opp_projection.optimal_total_points
        opp_var = projection_variance(opp_projection)
        opp_final = round(opp_score + opp_remaining, 2)
        print(f"  Opponent: {opp_team.team_name}")
        print(f"  Current score: {my_score} - {opp_score}")
        for label, result in (("no moves", baseline), ("with moves", optimal)):
            prob = win_probability(
                my_score,
                result.optimal_total_points,
                projection_variance(result),
                opp_score,
                opp_remaining,
                opp_var,
            )
            my_final = round(my_score + result.optimal_total_points, 2)
            print(
                f"  Projected final ({label}): {my_final} - {opp_final}"
                f"  ->  win probability {prob:.0%}"
            )
