"""Player-value prediction methods, swappable by name.

Every method answers the same question: given a player's games so far, how many
fantasy points per game should we expect from them next? They share one signature:

    predict(game_log, as_of) -> expected fantasy points per game

- `game_log` is a list of Game(day, points, minutes) for each game played, oldest
  first. `day` is any increasing day number (ESPN scoringPeriodId, or
  date.toordinal()); `minutes` may be None if the source doesn't provide it.
- `as_of` is the day being predicted from; only games before it are passed in.
  Methods that look at "the last N days" measure from here.
- Methods registered with `uses_context=True` also get a Context (last season's
  games, league-wide points per minute) as a third argument.

Separately, GameAdjustments scale a per-game prediction for a specific upcoming
game (opponent, back-to-back). Fit them with fit_game_adjustments(). A
TeammatesOutModel scales it for minutes freed up by injured teammates.

The live optimizer falls back to `get_method(DEFAULT_METHOD)` for players the learned
model can't cover. FormulaPredictor wraps any method (plus adjustments, by name) for
evaluation/backtest.py. To add a method, write a function with the signature above
and register it at the bottom of this file.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

from predictor.base import Predictor


class Game(NamedTuple):
    day: int
    points: float
    minutes: float | None = None
    opponent: str | None = None  # opponent team abbreviation
    b2b: bool = False  # second night of a back-to-back for the player's team
    # Vegas line for the game, from the player's team's side (None if unknown):
    team_total: float | None = None  # implied team points = total/2 - spread/2
    spread: float | None = None  # team's point spread; negative = favored


GameLog = list[Game]
PredictFn = Callable[..., float]


@dataclass(frozen=True)
class Context:
    """Extra information some methods use beyond the player's own season log."""

    prior_season: GameLog | None = None  # the player's games last season
    league_rate: float | None = None  # league-wide fantasy points per minute so far


@dataclass(frozen=True)
class PredictionMethod:
    name: str
    description: str
    predict: PredictFn
    uses_context: bool = False

    def __call__(self, game_log: GameLog, as_of: int, ctx: Context | None = None) -> float:
        if not game_log:
            return 0.0
        if self.uses_context:
            return self.predict(game_log, as_of, ctx or Context())
        return self.predict(game_log, as_of)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _points(game_log: GameLog) -> list[float]:
    return [g.points for g in game_log]


# --- Simple averages ----------------------------------------------------------------


def season_average(game_log: GameLog, as_of: int) -> float:
    """Average of every game so far this season."""
    return _mean(_points(game_log))


def last_n_games(n: int) -> PredictionMethod:
    return PredictionMethod(
        name=f"last {n} avg",
        description=f"Raw average of the last {n} games.",
        predict=lambda log, as_of: _mean(_points(log)[-n:]),
    )


# --- Original 50/30/20 blend ----------------------------------------------------------


def old_blend(game_log: GameLog, as_of: int) -> float:
    """50% last-7-days + 30% last-15-days + 20% season (the tool's original method)."""
    season = season_average(game_log, as_of)
    l7 = [g.points for g in game_log if g.day >= as_of - 7]
    l15 = [g.points for g in game_log if g.day >= as_of - 15]
    if l7 and l15:
        return 0.50 * _mean(l7) + 0.30 * _mean(l15) + 0.20 * season
    if l7:
        return 0.65 * _mean(l7) + 0.35 * season
    return season


# --- Consistency-weighted shrinkage ---------------------------------------------------
# Start at the season average and move toward recent form only as far as the evidence
# justifies. The weight on the last n games is
#     w = n / (n + k),   k = (per-game SD / (f * season avg))^2
# Erratic players (high per-game SD) get a large k, so one big game barely moves them;
# steady players get a small k, so a real trend in their recent games counts for a lot.
# `f` is how much a player's true level plausibly shifts within a season, as a fraction
# of their average: higher f = trust recent games more.

DEFAULT_GAME_CV = 0.35  # assumed per-game SD / average when too few games to measure
MIN_GAMES_FOR_SD = 5


def shrink_toward_season(
    season_avg: float,
    recent_avg: float,
    recent_games: int,
    per_game_sd: float,
    form_shift_fraction: float,
) -> float:
    """Move the season average toward recent form by its credibility weight."""
    if season_avg <= 0.0 or recent_games <= 0:
        return season_avg
    k = (per_game_sd / (form_shift_fraction * season_avg)) ** 2
    weight = recent_games / (recent_games + k)
    return season_avg + weight * (recent_avg - season_avg)


def per_game_sd(points: list[float], season_avg: float) -> float:
    if len(points) >= MIN_GAMES_FOR_SD:
        mean = _mean(points)
        return (sum((p - mean) ** 2 for p in points) / (len(points) - 1)) ** 0.5
    return DEFAULT_GAME_CV * season_avg


def shrinkage(recent_games: int, form_shift_fraction: float) -> PredictionMethod:
    def predict(game_log: GameLog, as_of: int) -> float:
        pts = _points(game_log)
        season = _mean(pts)
        recent = pts[-recent_games:]
        return shrink_toward_season(
            season, _mean(recent), len(recent), per_game_sd(pts, season), form_shift_fraction
        )

    return PredictionMethod(
        name=f"shrink n={recent_games} f={form_shift_fraction:.2f}",
        description=(
            f"Season avg moved toward the last {recent_games} games, weighted by "
            f"consistency (form shift {form_shift_fraction:.0%})."
        ),
        predict=predict,
    )


# --- Minutes x points-per-minute ------------------------------------------------------
# Fantasy points = minutes x points per minute, and the two behave differently:
# per-minute production is a fairly stable skill (noisy game to game), while minutes
# shift for real, lasting reasons (injuries, rotation changes, trades). So each part
# gets its own shrinkage: minutes can follow recent games closely (high f), while the
# per-minute rate stays near the season rate (low f, or exactly the season rate).


def minutes_model(
    recent_games: int, minutes_shift: float, rate_shift: float | None
) -> PredictionMethod:
    def predict(game_log: GameLog, as_of: int) -> float:
        played = [g for g in game_log if g.minutes]
        if len(played) < len(game_log) or not played:
            # No minutes data: fall back to consistency-weighted points.
            return fallback(game_log, as_of)

        mins = [float(g.minutes) for g in played]
        season_min = _mean(mins)
        recent_min = mins[-recent_games:]
        proj_min = shrink_toward_season(
            season_min,
            _mean(recent_min),
            len(recent_min),
            per_game_sd(mins, season_min),
            minutes_shift,
        )

        season_rate = sum(g.points for g in played) / sum(mins)
        if rate_shift is None:
            rate = season_rate
        else:
            recent = played[-recent_games:]
            recent_rate = sum(g.points for g in recent) / sum(float(g.minutes) for g in recent)
            rates = [g.points / float(g.minutes) for g in played]
            rate = shrink_toward_season(
                season_rate,
                recent_rate,
                len(recent),
                per_game_sd(rates, season_rate),
                rate_shift,
            )
        return max(proj_min, 0.0) * rate

    fallback = shrinkage(recent_games, 0.15)
    rate_label = "season" if rate_shift is None else f"{rate_shift:.2f}"
    return PredictionMethod(
        name=f"min n={recent_games} fm={minutes_shift:.2f} fr={rate_label}",
        description=(
            f"Projected minutes (last {recent_games} games, shift {minutes_shift:.0%}) x "
            f"points per minute ({'season rate' if rate_shift is None else f'shift {rate_shift:.0%}'})."
        ),
        predict=predict,
    )


# --- Better starting point for the per-minute rate ------------------------------------
# With few games played, a player's per-minute rate this season is noisy. Start from a
# prior rate worth `prior_minutes` minutes of play and let this season's minutes take
# over as they accumulate:
#     rate = (points this season + prior_minutes * prior rate) / (minutes + prior_minutes)
# The prior is the player's own rate last season ("last season"), falling back to the
# league-wide rate for rookies; or always the league-wide rate ("league").

MIN_PRIOR_SEASON_MINUTES = 200


def minutes_with_prior(
    recent_games: int,
    minutes_shift: float,
    prior: str,
    prior_minutes: float,
    minutes_half_life: float | None = None,
) -> PredictionMethod:
    """If minutes_half_life is set, minutes are a recency-weighted average (EWMA)
    instead of the shrunk last-N projection; recent_games/minutes_shift are ignored."""
    base = minutes_model(recent_games, minutes_shift, None)

    def predict(game_log: GameLog, as_of: int, ctx: Context) -> float:
        played = [g for g in game_log if g.minutes]
        if len(played) < len(game_log) or not played:
            return base(game_log, as_of)
        prior_rate = None
        if prior == "last season" and ctx.prior_season:
            prev = [g for g in ctx.prior_season if g.minutes]
            prev_min = sum(float(g.minutes) for g in prev)
            if prev_min >= MIN_PRIOR_SEASON_MINUTES:
                prior_rate = sum(g.points for g in prev) / prev_min
        if prior_rate is None:
            prior_rate = ctx.league_rate
        if prior_rate is None:
            return base(game_log, as_of)

        mins = [float(g.minutes) for g in played]
        if minutes_half_life is not None:
            proj_min = _ewma(mins, minutes_half_life)
        else:
            season_min = _mean(mins)
            recent_min = mins[-recent_games:]
            proj_min = shrink_toward_season(
                season_min, _mean(recent_min), len(recent_min),
                per_game_sd(mins, season_min), minutes_shift,
            )
        rate = (sum(g.points for g in played) + prior_minutes * prior_rate) / (
            sum(mins) + prior_minutes
        )
        return max(proj_min, 0.0) * rate

    if minutes_half_life is not None:
        name = f"ewma min h={minutes_half_life:g} prior={prior} k={prior_minutes:g}"
        minutes_desc = f"recency-weighted minutes (half-life {minutes_half_life:g} games)"
    else:
        name = f"min n={recent_games} fm={minutes_shift:.2f} prior={prior} k={prior_minutes:g}"
        minutes_desc = "projected minutes"
    return PredictionMethod(
        name=name,
        description=(
            f"{minutes_desc} x per-minute rate that starts from the {prior} rate, "
            f"worth {prior_minutes:g} minutes."
        ),
        predict=predict,
        uses_context=True,
    )


# --- Exponentially weighted averages --------------------------------------------------
# Weight every game by recency, halving every `half_life` games, instead of splitting
# games into "season" and "last N".


def _ewma(values: list[float], half_life: float) -> float:
    n = len(values)
    weights = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)


def ewma_points(half_life: float) -> PredictionMethod:
    return PredictionMethod(
        name=f"ewma pts h={half_life:g}",
        description=f"Recency-weighted points average, half-life {half_life:g} games.",
        predict=lambda log, as_of: _ewma(_points(log), half_life),
    )


def ewma_minutes(half_life: float) -> PredictionMethod:
    fallback = ewma_points(half_life)

    def predict(game_log: GameLog, as_of: int) -> float:
        played = [g for g in game_log if g.minutes]
        if len(played) < len(game_log) or not played:
            return fallback(game_log, as_of)
        mins = [float(g.minutes) for g in played]
        rate = sum(g.points for g in played) / sum(mins)
        return _ewma(mins, half_life) * rate

    return PredictionMethod(
        name=f"ewma min h={half_life:g}",
        description=(
            f"Recency-weighted minutes (half-life {half_life:g} games) x season "
            "points per minute."
        ),
        predict=predict,
    )


# --- Per-game adjustments (opponent, back-to-back) -------------------------------------


@dataclass(frozen=True)
class GameAdjustments:
    """Multipliers for a specific upcoming game, applied on top of any method."""

    opponent: dict[str, float] = field(default_factory=dict)
    b2b: float = 1.0

    def factor(self, game: Game, use_opponent: bool = True, use_b2b: bool = True) -> float:
        f = 1.0
        if use_opponent and game.opponent:
            f *= self.opponent.get(game.opponent, 1.0)
        if use_b2b and game.b2b:
            f *= self.b2b
        return f


def fit_game_adjustments(
    logs: Iterable[GameLog], prior_points: float = 2000.0
) -> GameAdjustments:
    """Estimate opponent and back-to-back multipliers from games already played.

    Each game's points are compared with that player's average, so a multiplier is
    (points scored) / (points expected) over all player-games in that situation.
    `prior_points` of expected points at a 1.0 multiplier are added to each, so
    thin samples (early season) stay close to no adjustment.
    """
    opp_pts: dict[str, float] = {}
    opp_exp: dict[str, float] = {}
    b2b_pts = b2b_exp = rest_pts = rest_exp = 0.0
    for log in logs:
        if not log:
            continue
        avg = _mean(_points(log))
        for g in log:
            if g.opponent:
                opp_pts[g.opponent] = opp_pts.get(g.opponent, 0.0) + g.points
                opp_exp[g.opponent] = opp_exp.get(g.opponent, 0.0) + avg
            if g.b2b:
                b2b_pts += g.points
                b2b_exp += avg
            else:
                rest_pts += g.points
                rest_exp += avg
    k = prior_points
    opponent = {o: (opp_pts[o] + k) / (opp_exp[o] + k) for o in opp_pts}
    b2b = ((b2b_pts + k) / (b2b_exp + k)) / ((rest_pts + k) / (rest_exp + k))
    return GameAdjustments(opponent=opponent, b2b=b2b)


# --- Teammates out ---------------------------------------------------------------------
# When a rotation player is out, his minutes go to his teammates. Each healthy teammate
# gets a share of the vacated minutes:
#
#     extra minutes = beta x out player's minutes x (1 - absorbed) x share
#
# - share: the player's projected minutes as a fraction of the healthy teammates'
#   total, with teammates who share a position with the absent player weighted
#   (1 + same_position) times as much.
# - beta: how much of the vacated time is redistributed predictably (fitted in the
#   backtest; the rest goes to deep bench, garbage time, and noise).
# - absorbed: how much of the absence the player's recent minutes already reflect.
#   If the teammate has been out for 10 games, the player's minutes projection has
#   already risen, so the boost fades out instead of being counted twice.
#
# A player's per-game prediction is scaled by (minutes + extra) / minutes, i.e. the
# per-minute scoring rate is assumed unchanged.

TEAMMATE_MINUTES_HALF_LIFE = 5.0  # matches the "ewma min h=5" minutes projection
MAX_MINUTES = 38.0


@dataclass(frozen=True)
class Teammate:
    minutes: float  # projected minutes when healthy
    position: str | None = None  # NBA.com style: "G", "F", "C", "G-F", "F-C", ...
    absorbed: float = 0.0  # absent teammates only: 0..1, see above


def projected_minutes(game_log: GameLog, half_life: float = TEAMMATE_MINUTES_HALF_LIFE) -> float:
    """Recency-weighted minutes over the games with known minutes."""
    mins = [float(g.minutes) for g in game_log if g.minutes]
    return _ewma(mins, half_life) if mins else 0.0


def absence_absorbed(
    teammate_missing: list[bool], half_life: float = TEAMMATE_MINUTES_HALF_LIFE
) -> float:
    """Recency-weighted share of the player's recent games (oldest first) the absent
    teammate missed: how much of the absence the player's minutes already reflect."""
    if not teammate_missing:
        return 0.0
    return _ewma([float(m) for m in teammate_missing], half_life)


def _share_position(a: str | None, b: str | None) -> bool:
    return bool(a and b and set(a.split("-")) & set(b.split("-")))


@dataclass(frozen=True)
class TeammatesOutModel:
    beta: float
    same_position: float = 0.0
    max_minutes: float = MAX_MINUTES

    @property
    def label(self) -> str:
        return f"tm b={self.beta:g} pos={self.same_position:g}"

    def extra_minutes(
        self, player: Teammate, healthy: list[Teammate], absent: list[Teammate]
    ) -> float:
        """Extra minutes for `player`; `healthy` includes the player himself."""
        gain = 0.0
        for out in absent:
            def weight(t: Teammate) -> float:
                return t.minutes * (1 + self.same_position * _share_position(t.position, out.position))

            total = sum(weight(t) for t in healthy)
            if total > 0:
                gain += self.beta * out.minutes * (1 - out.absorbed) * weight(player) / total
        capped = min(player.minutes + gain, max(self.max_minutes, player.minutes))
        return max(capped - player.minutes, 0.0)

    def factor(self, player: Teammate, healthy: list[Teammate], absent: list[Teammate]) -> float:
        if player.minutes <= 0:
            return 1.0
        return 1 + self.extra_minutes(player, healthy, absent) / player.minutes


# --- Vegas lines --------------------------------------------------------------------------
# The betting market's view of a game folds in pace, both defenses, rest, and (often)
# injury news. Two effects on a player's fantasy output:
#
# 1. Scoring environment: more team points means more possessions and more stats.
#        factor = (implied team total / player's usual implied team total) ^ alpha
#    "Usual" is the average over his own games so far, so a player on a fast team,
#    whose average already reflects that pace, is not double-counted.
# 2. Blowout risk: lopsided spreads cut starters' minutes and give them to the bench.
#        factor = 1 - blowout x (excess spread - usual excess spread) x role
#    where excess spread = max(|spread| - BLOWOUT_START, 0) and role runs from +1 for a
#    36-minute starter to -1 for a 12-minute reserve (who gains minutes instead).
#
# Games without a line get no adjustment, so this is safe to apply when lines are only
# posted a day or two ahead.

BLOWOUT_START = 6.0
MAX_VEGAS_FACTOR_CHANGE = 0.35  # clip each game's factor to [0.65, 1.35]


def _excess_spread(spread: float) -> float:
    return max(abs(spread) - BLOWOUT_START, 0.0)


@dataclass(frozen=True)
class VegasModel:
    alpha: float  # elasticity of fantasy points to implied team total
    blowout: float = 0.0  # minutes-share change per point of excess spread, at full role

    @property
    def label(self) -> str:
        return f"vegas a={self.alpha:g} bo={self.blowout:g}"

    def factor(self, game: Game, history: GameLog, minutes: float | None = None) -> float:
        """Multiplier for `game` given the player's earlier games (with lines)."""
        f = 1.0
        totals = [g.team_total for g in history if g.team_total]
        if game.team_total and totals:
            f *= (game.team_total / _mean(totals)) ** self.alpha
        spreads = [g.spread for g in history if g.spread is not None]
        if self.blowout and game.spread is not None and spreads and minutes:
            role = max(min((minutes - 24.0) / 12.0, 1.0), -1.0)
            usual = _mean([_excess_spread(s) for s in spreads])
            f *= 1 - self.blowout * (_excess_spread(game.spread) - usual) * role
        return min(max(f, 1 - MAX_VEGAS_FACTOR_CHANGE), 1 + MAX_VEGAS_FACTOR_CHANGE)


VEGAS_MODELS = [
    VegasModel(alpha, blowout) for alpha in (0.5, 1.0, 1.5) for blowout in (0.0, 0.01, 0.02)
]


TEAMMATES_OUT_MODELS = [
    TeammatesOutModel(beta, pos) for beta in (0.25, 0.5, 0.75) for pos in (0.0, 2.0)
]


# --- Registry -------------------------------------------------------------------------


def _build_registry() -> dict[str, PredictionMethod]:
    methods = [
        PredictionMethod("season avg", "Average of every game so far.", season_average),
        last_n_games(5),
        PredictionMethod("old 50/30/20 blend", old_blend.__doc__ or "", old_blend),
    ]
    for n in (3, 5, 8, 10):
        for f in (0.05, 0.10, 0.15, 0.25, 0.40):
            methods.append(shrinkage(n, f))
    for n in (3, 5, 8):
        for fm in (0.20, 0.40, 0.80):
            for fr in (None, 0.10):
                methods.append(minutes_model(n, fm, fr))
    for prior in ("league", "last season"):
        for k in (100, 250, 500, 1000):
            methods.append(minutes_with_prior(8, 0.20, prior, k))
    for h in (3, 5, 8):
        for k in (150, 250, 400):
            methods.append(minutes_with_prior(8, 0.20, "last season", k, minutes_half_life=h))
    for h in (5, 10, 20, 40):
        methods.append(ewma_points(h))
    for h in (5, 10, 20):
        methods.append(ewma_minutes(h))
    return {m.name: m for m in methods}


METHODS: dict[str, PredictionMethod] = _build_registry()

# Method the live optimizer uses. Change this to swap methods everywhere.
DEFAULT_METHOD = "min n=8 fm=0.20 fr=season"  # best in backtest, 2022-23 to 2025-26


def get_method(name: str) -> PredictionMethod:
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(
            f"Unknown method '{name}'. Available: {', '.join(METHODS)}"
        ) from None


# --- As an evaluated predictor ----------------------------------------------------------


def adjustment_suffixes() -> dict[str, list[str]]:
    """Name suffix -> per-game factor columns (predictor.features.FACTOR_COLUMNS)."""
    out = {" +opp": ["opp"], " +b2b": ["b2b"], " +opp+b2b": ["opp+b2b"]}
    for m in [*TEAMMATES_OUT_MODELS, *VEGAS_MODELS]:
        out[f" +{m.label}"] = [m.label]
        out[f" +opp+{m.label}"] = ["opp", m.label]
    return out


def adjusted_names(base: str) -> list[str]:
    """Every adjusted variant of a base method's name."""
    return [base + s for s in adjustment_suffixes()]


class FormulaPredictor(Predictor):
    """A hand-built method, optionally times per-game adjustment factors."""

    def __init__(self, name: str, base: str, factors: list[str]):
        self.name, self.base, self.factors = name, base, factors

    @classmethod
    def from_name(cls, name: str) -> "FormulaPredictor":
        if name in METHODS:
            return cls(name, name, [])
        for suffix, factors in sorted(adjustment_suffixes().items(), key=lambda kv: -len(kv[0])):
            if name.endswith(suffix) and name[: -len(suffix)] in METHODS:
                return cls(name, name[: -len(suffix)], factors)
        raise ValueError(
            f"Unknown method '{name}'. Formulas: {', '.join(METHODS)}; optionally followed by "
            "' +opp', ' +b2b', ' +opp+b2b', ' +tm b=.. pos=..', ' +vegas a=.. bo=..' "
            "(or ' +opp+tm ...', ' +opp+vegas ...'); or 'lgbm', 'transformer', 'mean(A; B)'."
        )

    def fit(self, data, season: str) -> None:
        pass

    def formula_bases(self) -> list[str]:
        return [self.base]

    def predict(self, data, season: str):
        cols = data.formula_columns(season, [self.base])
        p = cols[self.base].to_numpy(float).copy()
        for f in self.factors:
            p *= cols[f].to_numpy(float)
        return p

