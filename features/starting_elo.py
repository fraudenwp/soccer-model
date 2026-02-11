import pandas as pd
import json, os

BASE_ELO = 1500
SCALE = 5
FIRST_SEASON_ID = 2150      # 2005/06 

PATH = r"..\data\sportmonks\standings_raw"
FILENAME = "standings_data_2005_2006.json"
DIR = os.path.join(PATH, FILENAME)

with open(DIR, "r", encoding="utf-8") as file:
    data = json.load(file)["data"]

df_data = pd.DataFrame.from_dict(data)
league_mean_points = df_data["points"].mean()

df_data["initial_elo"] = BASE_ELO + (df_data["points"] - league_mean_points) * SCALE

df_elo = df_data[["participant_id", "season_id", "initial_elo"]]
df_elo.to_parquet("initial_elo.parquet", index=False)