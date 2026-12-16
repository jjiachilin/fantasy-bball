import math
from datetime import date
from optimizer.models import OptimizationResult, PlayerInput, ScheduledMove
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

SLOT_ELIGIBILITY: dict[str, set[str]] = {
    "PG": {"PG"},
    "SG": {"SG"},
    "SF": {"SF"},
    "PF": {"PF"},
    "C": {"C"},
    "G": {"PG", "SG"},
    "F": {"SF", "PF"},
    "UTIL": {"PG", "SG", "SF", "PF", "C"},
}


def can_fill_slot(player_positions: tuple[str, ...], slot_name: str) -> bool:
    base_slot = slot_name.split("_")[0]
    allowed = SLOT_ELIGIBILITY.get(base_slot, set())
    return any(pos in allowed for pos in player_positions)


def solve_weekly_milp(
    players: list[PlayerInput],
    matchup_dates: list[date],
    lineup_slots: list[str],
    max_roster_size: int,
    acquisitions_cap: int,
    same_day_adds_eligible: bool = True,
    max_adds_per_day: int | None = None,
    fixed_adds: set[tuple[int, date]] | None = None,
    fixed_drops: set[tuple[int, date]] | None = None,
) -> OptimizationResult:
    """Solve the exact weekly streaming + positional lineup problem via HiGHS MILP.

    If `fixed_adds`/`fixed_drops` are given (sets of (player_id, date)), the add/drop
    schedule is pinned to exactly those events and only the daily lineups are optimized.
    """
    pin_moves = fixed_adds is not None or fixed_drops is not None
    fixed_adds = fixed_adds or set()
    fixed_drops = fixed_drops or set()
    num_p = len(players)
    num_t = len(matchup_dates)
    num_s = len(lineup_slots)

    offset_r = 0
    offset_a = num_p * num_t
    offset_d = 2 * num_p * num_t
    offset_x = 3 * num_p * num_t
    total_vars = offset_x + num_p * num_s * num_t

    def idx_r(p: int, t: int) -> int:
        return offset_r + p * num_t + t

    def idx_a(p: int, t: int) -> int:
        return offset_a + p * num_t + t

    def idx_d(p: int, t: int) -> int:
        return offset_d + p * num_t + t

    def idx_x(p: int, s: int, t: int) -> int:
        return offset_x + (p * num_s + s) * num_t + t

    c = np.zeros(total_vars, dtype=float)
    lb = np.zeros(total_vars, dtype=float)
    ub = np.ones(total_vars, dtype=float)

    for p_i, player in enumerate(players):
        for t_i, day in enumerate(matchup_dates):
            c[idx_a(p_i, t_i)] = 1e-4
            if not player.is_droppable:
                ub[idx_d(p_i, t_i)] = 0.0
            if pin_moves:
                key = (player.player_id, day)
                a_val = 1.0 if key in fixed_adds else 0.0
                d_val = 1.0 if key in fixed_drops else 0.0
                lb[idx_a(p_i, t_i)] = ub[idx_a(p_i, t_i)] = a_val
                lb[idx_d(p_i, t_i)] = ub[idx_d(p_i, t_i)] = d_val

            pts = float(player.daily_points.get(day, 0.0))
            for s_i, slot in enumerate(lineup_slots):
                if can_fill_slot(player.positions, slot) and pts > 0.0:
                    c[idx_x(p_i, s_i, t_i)] = -pts
                else:
                    ub[idx_x(p_i, s_i, t_i)] = 0.0

    rows: list[np.ndarray] = []
    lhs: list[float] = []
    rhs: list[float] = []

    def add_row(coeffs: dict[int, float], lower: float, upper: float) -> None:
        row = np.zeros(total_vars, dtype=float)
        for k, v in coeffs.items():
            row[k] = v
        rows.append(row)
        lhs.append(lower)
        rhs.append(upper)

    # 1. Roster flow conservation: r[p, t] - r[p, t-1] - a[p, t] + d[p, t] == 0
    for p_i, player in enumerate(players):
        init_val = 1.0 if player.is_on_initial_roster else 0.0
        for t_i in range(num_t):
            if t_i == 0:
                add_row(
                    {
                        idx_r(p_i, 0): 1.0,
                        idx_a(p_i, 0): -1.0,
                        idx_d(p_i, 0): 1.0,
                    },
                    init_val,
                    init_val,
                )
            else:
                add_row(
                    {
                        idx_r(p_i, t_i): 1.0,
                        idx_r(p_i, t_i - 1): -1.0,
                        idx_a(p_i, t_i): -1.0,
                        idx_d(p_i, t_i): 1.0,
                    },
                    0.0,
                    0.0,
                )

    # 2. Daily active roster size limit
    for t_i in range(num_t):
        add_row(
            {idx_r(p_i, t_i): 1.0 for p_i in range(num_p)},
            0.0,
            float(max_roster_size),
        )

    # 3. Weekly acquisition cap
    add_row(
        {idx_a(p_i, t_i): 1.0 for p_i in range(num_p) for t_i in range(num_t)},
        0.0,
        float(acquisitions_cap),
    )

    # Optional per-day add limit
    if max_adds_per_day is not None:
        for t_i in range(num_t):
            add_row(
                {idx_a(p_i, t_i): 1.0 for p_i in range(num_p)},
                0.0,
                float(max_adds_per_day),
            )

    # 4. At most one player per active lineup slot each day
    for t_i in range(num_t):
        for s_i in range(num_s):
            add_row(
                {idx_x(p_i, s_i, t_i): 1.0 for p_i in range(num_p)},
                0.0,
                1.0,
            )

    # 5. Each player fills at most one slot per day and must be rostered
    for p_i, player in enumerate(players):
        init_val = 1.0 if player.is_on_initial_roster else 0.0
        for t_i in range(num_t):
            coeffs = {idx_x(p_i, s_i, t_i): 1.0 for s_i in range(num_s)}
            if same_day_adds_eligible:
                coeffs[idx_r(p_i, t_i)] = -1.0
                add_row(coeffs, -np.inf, 0.0)
            else:
                if t_i == 0:
                    add_row(coeffs, -np.inf, init_val)
                else:
                    coeffs[idx_r(p_i, t_i - 1)] = -1.0
                    add_row(coeffs, -np.inf, 0.0)

    A = np.vstack(rows)
    constraints = LinearConstraint(A, np.array(lhs), np.array(rhs))
    integrality = np.ones(total_vars, dtype=int)
    bounds = Bounds(lb, ub)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP solver failed: {res.message}")

    sol = np.rint(res.x).astype(int)

    moves: list[ScheduledMove] = []
    add_events: set[tuple[int, date]] = set()
    drop_events: set[tuple[int, date]] = set()
    total_adds = 0
    for t_i, day in enumerate(matchup_dates):
        day_adds: list[str] = []
        day_drops: list[str] = []
        for p_i, player in enumerate(players):
            if sol[idx_a(p_i, t_i)] == 1:
                day_adds.append(f"{player.name} ({player.team})")
                add_events.add((player.player_id, day))
                total_adds += 1
            if sol[idx_d(p_i, t_i)] == 1:
                day_drops.append(f"{player.name} ({player.team})")
                drop_events.add((player.player_id, day))
        if day_adds or day_drops:
            moves.append(ScheduledMove(day=day, adds=day_adds, drops=day_drops))

    daily_lineups: dict[date, list[tuple[str, str, float]]] = {}
    optimal_pts = 0.0
    for t_i, day in enumerate(matchup_dates):
        starters: list[tuple[str, str, float]] = []
        for s_i, slot in enumerate(lineup_slots):
            for p_i, player in enumerate(players):
                if sol[idx_x(p_i, s_i, t_i)] == 1:
                    pts = float(player.daily_points.get(day, 0.0))
                    starters.append((slot, player.name, pts))
                    optimal_pts += pts
        daily_lineups[day] = starters

    return OptimizationResult(
        status="OPTIMAL",
        optimal_total_points=round(optimal_pts, 2),
        baseline_points=0.0,
        net_points_gained=0.0,
        total_acquisitions_used=total_adds,
        moves=moves,
        daily_lineups=daily_lineups,
        add_events=add_events,
        drop_events=drop_events,
    )


def attribute_move_gains(
    result: OptimizationResult,
    players: list[PlayerInput],
    matchup_dates: list[date],
    lineup_slots: list[str],
    max_roster_size: int,
    baseline_points: float,
) -> None:
    """Set `points_gained` on each move day in `result.moves`.

    Moves are applied cumulatively in date order: a day's gain is the optimal lineup
    total with all moves through that day, minus the total with moves through the
    previous move day. Gains therefore sum to the overall optimal-vs-baseline gain.
    """
    prev_points = baseline_points
    for move in sorted(result.moves, key=lambda m: m.day):
        adds = {e for e in result.add_events if e[1] <= move.day}
        drops = {e for e in result.drop_events if e[1] <= move.day}
        partial = solve_weekly_milp(
            players=players,
            matchup_dates=matchup_dates,
            lineup_slots=lineup_slots,
            max_roster_size=max_roster_size,
            acquisitions_cap=len(adds),
            fixed_adds=adds,
            fixed_drops=drops,
        )
        move.points_gained = round(partial.optimal_total_points - prev_points, 2)
        prev_points = partial.optimal_total_points


# Typical game-to-game spread of NBA fantasy points: a player's SD is roughly
# 35% of their average. This is a rule of thumb, not fitted to your league.
PER_GAME_POINTS_CV = 0.35


def projection_variance(result: OptimizationResult) -> float:
    """Variance of the projected remaining points, treating starter-games as independent."""
    return sum(
        (PER_GAME_POINTS_CV * pts) ** 2
        for starters in result.daily_lineups.values()
        for _, _, pts in starters
    )


def win_probability(
    my_current: float,
    my_remaining: float,
    my_variance: float,
    opp_current: float,
    opp_remaining: float,
    opp_variance: float,
) -> float:
    """P(my final score > opponent's), via a normal approximation of the final margin."""
    margin = (my_current + my_remaining) - (opp_current + opp_remaining)
    sd = math.sqrt(my_variance + opp_variance)
    if sd == 0.0:
        return 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
    return 0.5 * (1.0 + math.erf(margin / (sd * math.sqrt(2.0))))
