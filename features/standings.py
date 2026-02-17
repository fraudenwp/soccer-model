import pandas as pd
import json
import os

STANDINGS_PATH = r"data\sportmonks\standings_raw"
OUTPUT_PATH = r"data\sportmonks\standings.parquet"

FILES = os.listdir(STANDINGS_PATH)

records = []
for file in FILES:
    file_path = os.path.join(STANDINGS_PATH, file)
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)["data"] # season_id, participant_id, position, points
        for d in data:
            records.append({"season_id": d["season_id"], "team_id": d["participant_id"], "position": d["position"], "points": d["points"]})

df = pd.DataFrame.from_records(records)
df.to_parquet(OUTPUT_PATH, index=False)