import pandas as pd
import json, os

PATH = r"..\data\elo_updated.parquet"
SAVE_PATH = r"..\data\current_elo.parquet"

df = pd.read_parquet(PATH)
df = df.query("season_id == 25682")

home_elo = df[["fixture_id", "home_id", "home_elo_after"]].rename(columns={"fixture_id": "last_fixture_id", "home_id": "team_id", "home_elo_after": "current_elo"})
away_elo = df[["fixture_id", "away_id", "away_elo_after"]].rename(columns={"fixture_id": "last_fixture_id", "away_id": "team_id", "away_elo_after": "current_elo"})

all_teams_elo = pd.concat([home_elo, away_elo])

last_elo_ratings = all_teams_elo.sort_values("last_fixture_id").groupby("team_id").tail(1)

last_elo_ratings.to_parquet(SAVE_PATH, index=False)