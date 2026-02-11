import json
import pandas as pd
import requests
import os

API_TOKEN = ""

SEASONS_JSON_PATH = r"..\data\sportmonks\standings_raw.json"
SEASON_IDS = None

with open(SEASONS_JSON_PATH, "r", encoding="utf-8") as seasons: 
    SEASON_IDS = json.load(seasons)
    SEASON_IDS = SEASON_IDS["data"]["seasons"] # LAST 20 SEASONS, STARTING FROM 2005/26

BASE_URL = "https://api.sportmonks.com/v3/football/seasons/"
fixture_include = "&include=fixtures;fixtures.participants;fixtures.scores;fixtures.state"

for season in SEASON_IDS:
    season_id = season["id"]
    season_name = season["name"].replace("/", "_")

    url = BASE_URL + f"{season_id}?api_token={API_TOKEN}" + fixture_include
    response = requests.get(url)
    data = response.json()

    file_name = f"../data/fixtures_raw/fixture_detailed_data_{season_name}.json"


    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


""" REQUIRED
{
  "season_id": 25682,
  "fixture_id": 19442987,
  "date": "2025-09-27",
  "home_team": "Eyüpspor",
  "away_team": "Göztepe",
  "home_goals": 0,
  "away_goals": 0
}
"""