import json, os
import pandas as pd

SEASONS_PATH = r"..\data\sportmonks\fixtures_raw"
STANDINGS_PATH = r"..data\sportmonks\standings_raw"
SEASONS = os.listdir(SEASONS_PATH)


for season in SEASONS:
    records = []
    with open(os.path.join(SEASONS_PATH, season), "r", encoding="utf-8") as file:
        raw_data = json.load(file)
        df_json = raw_data["data"]
        df_json_fixtures = df_json["fixtures"]
 
    season_id = df_json["id"] # 1
    season_name = df_json["name"].replace("/", "_")
    for fixture in df_json_fixtures:
        if not fixture["state"]["id"] == 5:
            continue
        fixture_id = fixture["id"] # 2
        fixture_date = fixture["starting_at"] # 3
        participants = fixture["participants"]
        loc = participants[0]["meta"]["location"]
        if  loc == "home":
            home_id = participants[0]["id"] # 4
            away_id = participants[1]["id"] # 5
        else:
            home_id = participants[1]["id"]
            away_id = participants[0]["id"]
        scores = fixture["scores"]
        scores = [score for score in scores if score["description"] == "CURRENT"]
        home_goals = [score_["score"]["goals"] for score_ in scores if score_["participant_id"] == home_id][0]
        away_goals = [score_["score"]["goals"] for score_ in scores if score_["participant_id"] == away_id][0]

        records.append({"season_id": season_id, 
                        "fixture_id": fixture_id,
                        "date": fixture_date,
                        "home_id": home_id,
                        "away_id": away_id,
                        "home_goals": home_goals,
                        "away_goals": away_goals})

    df_season = pd.DataFrame.from_records(records)
    if df_season.empty: continue
    print(season_id, season_name, df_season.shape)
    file_name = f"../sportmonks/seasonal_processed/season_{season_name}_matches.parquet"
    df_season.to_parquet(file_name, engine="pyarrow", index=False)
    print(f"{season_name}.parquet yazıldı")
