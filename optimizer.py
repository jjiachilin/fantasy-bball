from datetime import date
from models import OptimizationResult, PlayerInput, ScheduledMove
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
) -> OptimizationResult:
    """Solve the exact weekly streaming + positional lineup problem via HiGHS MILP."""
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
    total_adds = 0
    for t_i, day in enumerate(matchup_dates):
        day_adds: list[str] = []
        day_drops: list[str] = []
        for p_i, player in enumerate(players):
            if sol[idx_a(p_i, t_i)] == 1:
                day_adds.append(f"{player.name} ({player.team})")
                total_adds += 1
            if sol[idx_d(p_i, t_i)] == 1:
                day_drops.append(f"{player.name} ({player.team})")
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
    )
