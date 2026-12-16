import truststore
truststore.inject_into_ssl()

from datetime import date
import os
import unicodedata
from espn_api.basketball import League
from optimizer.models import PlayerInput
from predictor.formulas import (
    DEFAULT_GAME_CV,
    DEFAULT_METHOD,
    Game,
    GameLog,
    get_method,
    shrink_toward_season,
)
import requests

TEAM_ABBR_MAP: dict[str, str] = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
}

VALID_POSITIONS = {"PG", "SG", "SF", "PF", "C"}


def normalize_name(name: str) -> str:
    """Lowercase, strip accents (e.g., ć -> c), remove punctuation, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = ascii_only.replace(".", "").replace("-", " ").lower()
    return " ".join(cleaned.split())


def is_player_protected(player_name: str, protected_queries: set[str]) -> bool:
    """Match exact or partial normalized player names against protected queries."""
    norm_player = normalize_name(player_name)
    for query in protected_queries:
        norm_query = normalize_name(query)
        if norm_query and (norm_query == norm_player or norm_query in norm_player):
            return True
    return False


def normalize_team(abbr: str | None) -> str:
    if not abbr:
        return "FA"
    cleaned = abbr.upper().strip()
    return TEAM_ABBR_MAP.get(cleaned, cleaned)


def connect_league() -> League:
    return League(
        league_id=int(os.environ["ESPN_LEAGUE_ID"]),
        year=int(os.environ.get("ESPN_YEAR", "2027")),
        espn_s2=(os.environ.get("ESPN_S2") or "").strip() or None,
        swid=(os.environ.get("ESPN_SWID") or "").strip() or None,
    )


def fetch_nba_schedule_by_date(dates: list[date]) -> dict[date, set[str]]:
    """Fetch active NBA teams playing on each date from ESPN's NBA scoreboard API."""
    schedule: dict[date, set[str]] = {}
    base_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"

    for d in dates:
        datestr = d.strftime("%Y%m%d")
        resp = requests.get(base_url, params={"dates": datestr}, timeout=10)
        resp.raise_for_status()
        payload = resp.json()

        playing_teams: set[str] = set()
        for event in payload.get("events", []):
            for comp in event.get("competitions", []):
                for competitor in comp.get("competitors", []):
                    abbr = competitor.get("team", {}).get("abbreviation")
                    if abbr:
                        playing_teams.add(normalize_team(abbr))
        schedule[d] = playing_teams

    return schedule


# Fallback when ESPN game logs are unavailable: shrink the last-7-days average toward
# the season average using its games-played count and an assumed per-game spread.
FALLBACK_FORM_SHIFT_FRACTION = 0.15


def extract_blended_per_game_points(
    player,
    game_log: GameLog | None = None,
    as_of: int = 0,
    method_name: str = DEFAULT_METHOD,
) -> float:
    """Expected fantasy points per game, from the chosen method in predictor/formulas.py.

    `game_log` is (scoringPeriodId, fantasy points) per game this season, oldest
    first; `as_of` is the current scoringPeriodId. Without a game log, falls back
    to ESPN's last-7-days split and its games-played count.
    """
    if game_log:
        return round(get_method(method_name)(game_log, as_of), 2)

    season_avg = float(getattr(player, "avg_points", 0.0) or 0.0)
    stats_dict = getattr(player, "stats", {}) or {}
    split = stats_dict.get(f"{getattr(player, 'year', None)}_last_7")
    if isinstance(split, dict):
        recent_avg = float(split.get("applied_avg") or 0.0)
        games = int((split.get("total") or {}).get("GP") or 0)
        if recent_avg > 0.0 and games > 0:
            return round(
                shrink_toward_season(
                    season_avg,
                    recent_avg,
                    games,
                    DEFAULT_GAME_CV * season_avg,
                    FALLBACK_FORM_SHIFT_FRACTION,
                ),
                2,
            )
    return round(season_avg, 2)


def fetch_game_logs_by_period(
    league: League, player_ids: list[int], chunk_size: int = 50
) -> dict[int, GameLog]:
    """Game(scoringPeriodId, fantasy points, minutes) per game this season, oldest first.

    Reads ESPN's player-card data: single-game (statSplitTypeId 5), actual (not
    projected, statSourceId 0) entries where the player logged a game (GP stat > 0).
    Players with no usable entries are left out, so callers fall back gracefully.
    """
    logs: dict[int, GameLog] = {}
    for i in range(0, len(player_ids), chunk_size):
        chunk = player_ids[i : i + chunk_size]
        data = league.espn_request.get_player_card(chunk, league.finalScoringPeriod)
        for entry in data.get("players", []):
            raw = entry.get("player", entry)
            games: GameLog = []
            for split in raw.get("stats", []):
                if (
                    split.get("seasonId") == league.year
                    and split.get("statSourceId") == 0
                    and split.get("statSplitTypeId") == 5
                    and float((split.get("stats") or {}).get("42", 0) or 0) > 0
                ):
                    minutes = (split.get("stats") or {}).get("40")
                    games.append(
                        Game(
                            day=int(split.get("scoringPeriodId", 0)),
                            points=float(split.get("appliedTotal", 0.0)),
                            minutes=float(minutes) if minutes is not None else None,
                        )
                    )
            if games:
                games.sort()
                logs[int(raw.get("id", entry.get("id", 0)))] = games
    return logs


def extract_positions(player) -> tuple[str, ...]:
    """Extract clean basketball positions (PG, SG, SF, PF, C) from eligibleSlots."""
    slots = getattr(player, "eligibleSlots", []) or []
    pos = tuple(sorted({s for s in slots if s in VALID_POSITIONS}))
    if pos:
        return pos
    primary = getattr(player, "position", "")
    return (primary,) if primary in VALID_POSITIONS else ("UTIL",)


def to_player_input(
    raw_player,
    on_roster: bool,
    matchup_dates: list[date],
    schedule_by_date: dict[date, set[str]],
    protected_queries: set[str] | None = None,
    game_logs: dict[int, GameLog] | None = None,
    as_of: int = 0,
    game_points: dict[int, dict[date, float]] | None = None,
) -> PlayerInput | None:
    """Convert an espn_api player into a PlayerInput with per-day projected points.

    `game_points` (player id -> {date: points}, from a per-game model such as
    live_gbm.LiveGBM) overrides the per-game method for players it covers.
    """
    injury_status = str(getattr(raw_player, "injuryStatus", "") or "").upper()
    if not on_roster and injury_status in {"OUT", "SUSPENSION", "INJURY_RESERVE"}:
        return None

    team_abbr = normalize_team(getattr(raw_player, "proTeam", ""))
    player_id = int(getattr(raw_player, "playerId", id(raw_player)))
    injury_factor = {"OUT": 0.0, "SUSPENSION": 0.0, "DAY_TO_DAY": 0.75}.get(injury_status, 1.0)
    model_points = (game_points or {}).get(player_id)
    if model_points is not None:
        daily_pts: dict[date, float] = {
            d: round(model_points.get(d, 0.0) * injury_factor, 2) for d in matchup_dates
        }
    else:
        per_game_pts = round(
            extract_blended_per_game_points(
                raw_player, (game_logs or {}).get(player_id), as_of
            ) * injury_factor,
            2,
        )
        daily_pts = {
            d: per_game_pts if team_abbr in schedule_by_date.get(d, set()) else 0.0
            for d in matchup_dates
        }

    name = str(raw_player.name)
    droppable = (
        True
        if not on_roster
        else not is_player_protected(name, protected_queries or set())
    )

    return PlayerInput(
        player_id=player_id,
        name=name,
        team=team_abbr,
        positions=extract_positions(raw_player),
        daily_points=daily_pts,
        is_on_initial_roster=on_roster,
        is_droppable=droppable,
    )


def safe_fetch_game_logs(league: League, player_ids: list[int]) -> dict[int, GameLog]:
    """fetch_game_logs_by_period, but warn and fall back to split averages on failure."""
    try:
        logs = fetch_game_logs_by_period(league, player_ids)
    except Exception as exc:  # network/format issues shouldn't kill the run
        print(f"Warning: couldn't fetch game logs ({exc}); using 7-day averages instead.")
        return {}
    if player_ids and not logs:
        print("Warning: ESPN returned no game logs; using 7-day averages instead.")
    return logs


def safe_predict_game_points(
    predictor, raw_players: list, game_logs: dict[int, GameLog], matchup_dates: list[date]
) -> dict[int, dict[date, float]]:
    """predictor.predict(...) (e.g. live_gbm.LiveGBM), or {} if there's no predictor or it
    fails, so every player falls back to the hand-built method."""
    if predictor is None:
        return {}
    try:
        return predictor.predict(raw_players, game_logs, matchup_dates)
    except Exception as exc:  # network/format issues shouldn't kill the run
        print(f"Warning: Model predictions failed ({exc}); using {DEFAULT_METHOD} instead.")
        return {}


def build_roster_inputs(
    team,
    matchup_dates: list[date],
    schedule_by_date: dict[date, set[str]],
    protected_queries: set[str] | None = None,
    game_logs: dict[int, GameLog] | None = None,
    as_of: int = 0,
    game_points: dict[int, dict[date, float]] | None = None,
) -> list[PlayerInput]:
    """Convert a fantasy team's active (non-IR) roster into PlayerInputs."""
    roster_inputs: list[PlayerInput] = []
    for p in team.roster:
        if str(getattr(p, "lineupSlot", "") or "") == "IR":
            continue
        converted = to_player_input(
            p, True, matchup_dates, schedule_by_date, protected_queries, game_logs, as_of,
            game_points,
        )
        if converted is not None:
            roster_inputs.append(converted)
    return roster_inputs


def fetch_current_matchup(league: League, team_id: int):
    """Return (my_score, opponent_team, opponent_score) for the current H2H matchup.

    Returns None if the league isn't head-to-head points or you have a bye.
    """
    for box in league.box_scores():
        if not hasattr(box, "home_score"):
            return None  # category leagues have no single point score
        home_id = getattr(box.home_team, "team_id", box.home_team)
        away_id = getattr(box.away_team, "team_id", box.away_team)
        if home_id == team_id:
            if not away_id:
                return None
            return box.home_score, box.away_team, box.away_score
        if away_id == team_id:
            if not home_id:
                return None
            return box.away_score, box.home_team, box.home_score
    return None


def build_milp_candidate_pool(
    league: League,
    team_id: int,
    matchup_dates: list[date],
    fa_fetch_size: int = 150,
    top_fa_candidates: int = 35,
    undroppable_names: set[str] | None = None,
    schedule_by_date: dict[date, set[str]] | None = None,
    predictor=None,
) -> list[PlayerInput]:
    """Pull live roster + top free agents with daily projected points for the MILP solver."""
    protected_queries = {n.strip() for n in (undroppable_names or set()) if n.strip()}
    if schedule_by_date is None:
        schedule_by_date = fetch_nba_schedule_by_date(matchup_dates)
    my_team = next(t for t in league.teams if t.team_id == team_id)
    raw_fas = league.free_agents(size=fa_fetch_size)
    game_logs = safe_fetch_game_logs(
        league, [p.playerId for p in my_team.roster] + [fa.playerId for fa in raw_fas]
    )
    game_points = safe_predict_game_points(
        predictor, list(my_team.roster) + list(raw_fas), game_logs, matchup_dates
    )

    roster_inputs = build_roster_inputs(
        my_team,
        matchup_dates,
        schedule_by_date,
        protected_queries,
        game_logs,
        int(league.scoringPeriodId),
        game_points,
    )

    for query in sorted(protected_queries):
        if not any(is_player_protected(p.name, {query}) for p in roster_inputs):
            print(
                f"Warning: Protected player '{query}' did not match anyone on your roster."
            )

    fa_inputs: list[PlayerInput] = []
    for fa in raw_fas:
        converted = to_player_input(
            fa,
            False,
            matchup_dates,
            schedule_by_date,
            game_logs=game_logs,
            as_of=int(league.scoringPeriodId),
            game_points=game_points,
        )
        if converted is not None and sum(converted.daily_points.values()) > 0:
            fa_inputs.append(converted)

    fa_inputs.sort(key=lambda x: sum(x.daily_points.values()), reverse=True)
    return roster_inputs + fa_inputs[:top_fa_candidates]
