from nba_api.stats.endpoints import commonallplayers

# Route all nba_api HTTP calls through curl_cffi with Chrome TLS impersonation
from sources.nba import patch_nba_http

patch_nba_http()

df = commonallplayers.CommonAllPlayers(
    is_only_current_season=1,
    season="2026-27",
    timeout=15,
).get_data_frames()[0]

print(df[["PERSON_ID", "DISPLAY_FIRST_LAST"]].head())
