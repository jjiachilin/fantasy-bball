import argparse
from datetime import date, timedelta
import os
from fetcher import build_milp_candidate_pool, connect_league
from optimizer import solve_weekly_milp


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
        default=35,
        help="Number of top free agents in the MILP candidate pool (default: 35).",
    )
    return parser.parse_args()


if __name__ == "__main__":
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

    players = build_milp_candidate_pool(
        league=league,
        team_id=team_id,
        matchup_dates=dates,
        fa_fetch_size=150,
        top_fa_candidates=args.fa_pool_size,
        undroppable_names=protected_players,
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
        print(f"  {move.day}: ADD {move.adds} | DROP {move.drops}")
