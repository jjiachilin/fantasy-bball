"""Fantasy-point scoring rules (box-score stats -> fantasy points), swappable by name.

Each system maps box-score stats to fantasy points. Stat keys follow NBA box-score
column names: PTS, FGM, FGA, FG3M, FG3A, FTM, FTA, OREB, DREB, REB, AST, STL, BLK,
TOV, PF. Optional bonuses: "DD" (double-double) and "TD" (triple-double).

Add a system by appending a ScoringSystem to SYSTEMS; it becomes selectable by name
everywhere (e.g. `python backtest.py --scoring my_league`).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

DOUBLE_DIGIT_STATS = ("PTS", "REB", "AST", "STL", "BLK")


@dataclass(frozen=True)
class ScoringSystem:
    name: str
    description: str
    weights: Mapping[str, float]
    bonuses: Mapping[str, float] = field(default_factory=dict)  # "DD", "TD"

    def points(self, stats: Mapping[str, float]) -> float:
        """Fantasy points for one game's box-score stats."""
        total = sum(w * float(stats.get(stat, 0) or 0) for stat, w in self.weights.items())
        if self.bonuses:
            doubles = sum(1 for s in DOUBLE_DIGIT_STATS if float(stats.get(s, 0) or 0) >= 10)
            if doubles >= 3:
                total += self.bonuses.get("TD", 0.0)
            if doubles >= 2:
                total += self.bonuses.get("DD", 0.0)
        return total

    def required_stats(self) -> set[str]:
        needed = set(self.weights)
        if self.bonuses:
            needed |= set(DOUBLE_DIGIT_STATS)
        return needed


SYSTEMS: dict[str, ScoringSystem] = {
    s.name: s
    for s in [
        ScoringSystem(
            name="espn_standard",
            description="ESPN default points league",
            weights={
                "PTS": 1, "FGM": 2, "FGA": -1, "FTM": 1, "FTA": -1, "FG3M": 1,
                "REB": 1, "AST": 2, "STL": 4, "BLK": 4, "TOV": -2,
            },
        ),
        ScoringSystem(
            name="yahoo_default",
            description="Yahoo default points league (same as NBA.com fantasy points)",
            weights={"PTS": 1, "REB": 1.2, "AST": 1.5, "STL": 3, "BLK": 3, "TOV": -1},
        ),
        # Template for a custom league (copy, rename, and edit values):
        # ScoringSystem(
        #     name="my_league",
        #     description="...",
        #     weights={"PTS": 1, "REB": 1, "AST": 1.5, "STL": 3, "BLK": 3, "TOV": -1},
        #     bonuses={"DD": 2, "TD": 5},
        # ),
    ]
}

DEFAULT_SYSTEM = "espn_standard"


def get_scoring_system(name: str) -> ScoringSystem:
    try:
        return SYSTEMS[name]
    except KeyError:
        raise ValueError(
            f"Unknown scoring system '{name}'. Available: {', '.join(SYSTEMS)}"
        ) from None
