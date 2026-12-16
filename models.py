from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class PlayerInput:
    player_id: int
    name: str
    team: str
    positions: tuple[str, ...]
    daily_points: dict[date, float]
    is_on_initial_roster: bool
    is_droppable: bool = True


@dataclass
class ScheduledMove:
    day: date
    adds: list[str]
    drops: list[str]
    points_gained: float | None = None


@dataclass
class OptimizationResult:
    status: str
    optimal_total_points: float
    baseline_points: float
    net_points_gained: float
    total_acquisitions_used: int
    moves: list[ScheduledMove]
    daily_lineups: dict[date, list[tuple[str, str, float]]]
    add_events: set[tuple[int, date]] = field(default_factory=set)
    drop_events: set[tuple[int, date]] = field(default_factory=set)
