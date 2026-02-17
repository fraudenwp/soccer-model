import pandas as pd

# Paths
FIXTURES_PATH = r"data\sportmonks\seasons_merged.parquet"
INITIAL_ELO_PATH = r"data\initial_elo.parquet"
ELO_PATH = r"data\elo_updated.parquet"
STANDINGS_PATH = r"data\sportmonks\standings.parquet"

# Load data
df_matches = pd.read_parquet(FIXTURES_PATH)
df_elo = pd.read_parquet(ELO_PATH)
df_standings = pd.read_parquet(STANDINGS_PATH)

# Merge Elo into matches
df = df_matches.merge(df_elo[["fixture_id","home_elo_before","away_elo_before"]], on="fixture_id", how="left")
df["elo_diff"] = df["home_elo_before"] - df["away_elo_before"]

# Sort matches chronologically
# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(["season_id", "date"]).reset_index(drop=True)

# Create rolling points table
rolling_records = []

for season, season_df in df.groupby("season_id"):
    
    # Initialize empty points dict
    team_points = {}
    team_games = {}

    for _, row in season_df.iterrows():
        home = row.home_id
        away = row.away_id
        
        # Init teams if not exist
        for t in [home, away]:
            if t not in team_points:
                team_points[t] = 0
                team_games[t] = 0
        
        # Save rolling snapshot BEFORE match
        rolling_records.append({
            "fixture_id": row.fixture_id,
            "home_points_before": team_points[home],
            "away_points_before": team_points[away],
            "home_games_before": team_games[home],
            "away_games_before": team_games[away],
        })
        
        # Update after match
        if row.home_goals > row.away_goals:
            team_points[home] += 3
        elif row.home_goals < row.away_goals:
            team_points[away] += 3
        else:
            team_points[home] += 1
            team_points[away] += 1
        
        team_games[home] += 1
        team_games[away] += 1

df_roll = pd.DataFrame(rolling_records)

# Merge rolling standings into main df
df = df.merge(df_roll, on="fixture_id", how="left")

# Normalize points by max possible points
df["home_points_norm"] = df["home_points_before"] / (df["home_games_before"] * 3).replace(0,1)
df["away_points_norm"] = df["away_points_before"] / (df["away_games_before"] * 3).replace(0,1)

# Targets
df["match_result"] = (df.home_goals > df.away_goals).astype(int) - (df.home_goals < df.away_goals).astype(int)
# home win = 1, draw = 0, away win = -1

df = df[df["season_id"] != 2150]

# Save final dataset
df.to_parquet("data/final_training_dataset_1.parquet", index=False)