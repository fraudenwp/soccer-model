import pandas as pd
import json, os
from pathlib import Path

PATH = Path(__file__).parent.parent / "data" / "elo_updated.parquet"
SAVE_PATH = Path(__file__).parent.parent / "data" / "current_elo.parquet"

df = pd.read_parquet(PATH)

# Dinamik olarak son sezonu bul (hardcoded season_id yerine)
latest_season = df["season_id"].max()
print(f"Son sezon: {latest_season}")

df = df.query("season_id == @latest_season")

home_elo = df[["fixture_id", "home_id", "home_elo_before"]].rename(
    columns={"fixture_id": "last_fixture_id", "home_id": "team_id", "home_elo_before": "current_elo"}
)
away_elo = df[["fixture_id", "away_id", "away_elo_before"]].rename(
    columns={"fixture_id": "last_fixture_id", "away_id": "team_id", "away_elo_before": "current_elo"}
)

all_teams_elo = pd.concat([home_elo, away_elo])

last_elo_ratings = all_teams_elo.sort_values("last_fixture_id").groupby("team_id").tail(1)

last_elo_ratings.to_parquet(str(SAVE_PATH), index=False)
print(f"Current ELO: {len(last_elo_ratings)} takim -> {SAVE_PATH}")