from datetime import date
import os
import unicodedata
from espn_api.basketball import League
from models import PlayerInput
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
        espn_s2=os.environ.get("ESPN_S2"),
        swid=os.environ.get("ESPN_SWID"),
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


def extract_blended_per_game_points(player) -> float:
    """Blend last-7 / last-15 recent fantasy point averages with season average."""
    season_avg = float(getattr(player, "avg_points", 0.0) or 0.0)
    stats_dict = getattr(player, "stats", {}) or {}

    recent_7_avg = None
    recent_15_avg = None

    for key, split_data in stats_dict.items():
        if not isinstance(split_data, dict):
            continue
        avg_val = split_data.get("avg_points")
        if avg_val is None:
            continue
        key_str = str(key)
        if "7" in key_str:
            recent_7_avg = float(avg_val)
        elif "15" in key_str:
            recent_15_avg = float(avg_val)

    if recent_7_avg is not None and recent_15_avg is not None:
        return round(0.50 * recent_7_avg + 0.30 * recent_15_avg + 0.20 * season_avg, 2)
    if recent_7_avg is not None:
        return round(0.65 * recent_7_avg + 0.35 * season_avg, 2)
    return round(season_avg, 2)


def extract_positions(player) -> tuple[str, ...]:
    """Extract clean basketball positions (PG, SG, SF, PF, C) from eligibleSlots."""
    slots = getattr(player, "eligibleSlots", []) or []
    pos = tuple(sorted({s for s in slots if s in VALID_POSITIONS}))
    if pos:
        return pos
    primary = getattr(player, "position", "")
    return (primary,) if primary in VALID_POSITIONS else ("UTIL",)


def build_milp_candidate_pool(
    league: League,
    team_id: int,
    matchup_dates: list[date],
    fa_fetch_size: int = 150,
    top_fa_candidates: int = 35,
    undroppable_names: set[str] | None = None,
) -> list[PlayerInput]:
    """Pull live roster + top free agents with daily projected points for the MILP solver."""
    protected_queries = {n.strip() for n in (undroppable_names or set()) if n.strip()}
    schedule_by_date = fetch_nba_schedule_by_date(matchup_dates)
    my_team = next(t for t in league.teams if t.team_id == team_id)

    def to_player_input(raw_player, on_roster: bool) -> PlayerInput | None:
        injury_status = str(getattr(raw_player, "injuryStatus", "") or "").upper()
        if not on_roster and injury_status in {
            "OUT",
            "SUSPENSION",
            "INJURY_RESERVE",
        }:
            return None

        team_abbr = normalize_team(getattr(raw_player, "proTeam", ""))
        per_game_pts = extract_blended_per_game_points(raw_player)
        if injury_status in {"OUT", "SUSPENSION"}:
            per_game_pts = 0.0
        elif injury_status == "DAY_TO_DAY":
            per_game_pts = round(per_game_pts * 0.75, 2)

        daily_pts: dict[date, float] = {}
        for d in matchup_dates:
            if team_abbr in schedule_by_date.get(d, set()):
                daily_pts[d] = per_game_pts
            else:
                daily_pts[d] = 0.0

        name = str(raw_player.name)
        droppable = (
            True if not on_roster else not is_player_protected(name, protected_queries)
        )

        return PlayerInput(
            player_id=int(getattr(raw_player, "playerId", id(raw_player))),
            name=name,
            team=team_abbr,
            positions=extract_positions(raw_player),
            daily_points=daily_pts,
            is_on_initial_roster=on_roster,
            is_droppable=droppable,
        )

    roster_inputs: list[PlayerInput] = []
    for p in my_team.roster:
        lineup_slot = str(getattr(p, "lineupSlot", "") or "")
        if lineup_slot == "IR":
            continue
        converted = to_player_input(p, on_roster=True)
        if converted is not None:
            roster_inputs.append(converted)

    for query in sorted(protected_queries):
        if not any(is_player_protected(p.name, {query}) for p in roster_inputs):
            print(
                f"Warning: Protected player '{query}' did not match anyone on your roster."
            )

    raw_fas = league.free_agents(size=fa_fetch_size)
    fa_inputs: list[PlayerInput] = []
    for fa in raw_fas:
        converted = to_player_input(fa, on_roster=False)
        if converted is not None and sum(converted.daily_points.values()) > 0:
            fa_inputs.append(converted)

    fa_inputs.sort(key=lambda x: sum(x.daily_points.values()), reverse=True)
    return roster_inputs + fa_inputs[:top_fa_candidates]
