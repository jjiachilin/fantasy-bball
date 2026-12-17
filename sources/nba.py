"""NBA data from public sources, cached to data/: box scores (stats.nba.com via nba_api),
pre-game Vegas lines (ESPN's public odds API) and player positions. No ESPN login."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import statistics
import time

import truststore

truststore.inject_into_ssl()

import pandas as pd

from curl_cffi import requests as _cffi_requests


class _ChromeSession(_cffi_requests.Session):
    """curl_cffi Session that always impersonates Chrome."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("impersonate", "chrome")
        super().__init__(*args, **kwargs)


def patch_nba_http() -> None:
    """Route all nba_api calls to stats.nba.com through curl_cffi with Chrome TLS
    impersonation — stats.nba.com's CDN blocks the default requests TLS
    fingerprint (see test_nba_api.py). nba_api only uses `requests.Session()`
    and `requests.RequestException` from that module, so a small facade with
    the curl_cffi equivalents is enough."""
    from types import SimpleNamespace

    from curl_cffi.curl import CurlError

    import nba_api.library.http as nba_http

    nba_http.requests = SimpleNamespace(
        Session=_ChromeSession,
        RequestException=CurlError,
    )


patch_nba_http()

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data"
CHECKPOINT_DIR = CACHE_DIR / "checkpoints"  # trained model weights
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[-2:]}"



def seasons_between(first: str, last: str) -> list[str]:
    out, s = [], last
    while s >= first:
        out.append(s)
        s = previous_season(s)
    return out[::-1]


def _with_retries(fn, attempts: int = 4, backoff: float = 5.0):
    """Run a stats.nba.com fetch with retries and exponential backoff (its paginated
    responses are slow and often time out or get rate-limited)."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - any network failure is retryable
            last = exc
            if i < attempts - 1:
                time.sleep(backoff * (2 ** i))
    raise last


def load_season_box_scores(season: str) -> pd.DataFrame:
    """Every regular-season player-game for a season, cached to data/ after first fetch."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"player_games_{season}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["GAME_DATE"])

    def fetch() -> pd.DataFrame:
        from nba_api.stats.endpoints import leaguegamelog

        df = leaguegamelog.LeagueGameLog(
            season=season,
            player_or_team_abbreviation="P",
            season_type_all_star="Regular Season",
            timeout=60,
        ).get_data_frames()[0]
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        return df

    df = _with_retries(fetch)
    df.to_csv(cache, index=False)
    return df


ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_ODDS = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/"
    "events/{id}/competitions/{id}/odds"
)
ESPN_TO_NBA = {"NY": "NYK", "SA": "SAS", "GS": "GSW", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
FETCH_THREADS = 8


def _get_json(url: str, **params) -> dict:
    import requests

    for attempt in range(3):
        try:
            r = requests.get(url, params=params or None, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 2:
                raise
    return {}


def _home_spread_and_total(odds: dict, home: str, away: str) -> tuple[float | None, float | None]:
    """Median pre-game line across sportsbooks: (home team's spread, game total)."""
    spreads, totals = [], []
    for item in odds.get("items", []):
        if "live" in item.get("provider", {}).get("name", "").lower():
            continue
        if item.get("overUnder"):
            totals.append(float(item["overUnder"]))
        details = (item.get("details") or "").split()
        if details and details[0].upper() in ("EVEN", "PK", "PICK"):
            spreads.append(0.0)
        elif len(details) == 2:
            try:
                fav, line = ESPN_TO_NBA.get(details[0], details[0]), float(details[1])
            except ValueError:
                continue
            if fav == home:
                spreads.append(line)
            elif fav == away:
                spreads.append(-line)
    return (
        statistics.median(spreads) if spreads else None,
        statistics.median(totals) if totals else None,
    )


def load_vegas_lines(season: str, game_dates: list[date]) -> pd.DataFrame:
    """Pre-game line per game: DAY, HOME, AWAY, HOME_SPREAD, TOTAL. Cached to data/."""
    cache = CACHE_DIR / f"vegas_lines_{season}.csv"
    if cache.exists():
        return pd.read_csv(cache)

    def games_on(d: date) -> list[tuple[int, str, str, str]]:
        events = _get_json(ESPN_SCOREBOARD, dates=d.strftime("%Y%m%d")).get("events", [])
        out = []
        for e in events:
            teams = {c["homeAway"]: c["team"]["abbreviation"] for c in e["competitions"][0]["competitors"]}
            out.append((d.toordinal(), e["id"],
                        ESPN_TO_NBA.get(teams["home"], teams["home"]),
                        ESPN_TO_NBA.get(teams["away"], teams["away"])))
        return out

    def line_for(game: tuple[int, str, str, str]) -> dict:
        day, eid, home, away = game
        try:
            spread, total = _home_spread_and_total(_get_json(ESPN_ODDS.format(id=eid)), home, away)
        except Exception:
            spread = total = None
        return {"DAY": day, "HOME": home, "AWAY": away, "HOME_SPREAD": spread, "TOTAL": total}

    print(f"{season}: fetching Vegas lines for {len(game_dates)} dates from ESPN (one-time)...")
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        games = [g for day in pool.map(games_on, game_dates) for g in day]
        rows = list(pool.map(line_for, games))
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def team_lines(lines: pd.DataFrame) -> dict[tuple[str, int], tuple[float, float]]:
    """(team, day) -> (implied team total, team spread) for games with a full line."""
    out = {}
    for row in lines.dropna(subset=["HOME_SPREAD", "TOTAL"]).itertuples(index=False):
        for team, spread in ((row.HOME, row.HOME_SPREAD), (row.AWAY, -row.HOME_SPREAD)):
            out[(team, int(row.DAY))] = (row.TOTAL / 2 - spread / 2, float(spread))
    return out


def load_positions() -> dict[int, str]:
    """NBA.com position ("G", "F-C", ...) for every player ever, cached to data/."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / "player_positions.csv"
    if not cache.exists():
        def fetch() -> pd.DataFrame:
            from nba_api.stats.endpoints import playerindex

            return playerindex.PlayerIndex(historical_nullable="1", timeout=60).get_data_frames()[0]

        df = _with_retries(fetch)
        df[["PERSON_ID", "POSITION"]].to_csv(cache, index=False)
    df = pd.read_csv(cache).dropna()
    return dict(zip(df["PERSON_ID"].astype(int), df["POSITION"].astype(str)))
