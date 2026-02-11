import requests
import pandas as pd
import json

api_token = 'N2HLaeL85Cm2Lr7CboeguRydQSeJoa4jVIUSUjOSuxJbpyZy1swEU2ualUrV' # till 18.02.26
base_url = 'https://api.sportmonks.com/v3/football'
league_id = '600'  # Turkey Süper Lig ID


url = f"https://api.sportmonks.com/v3/football/leagues/600?api_token={api_token}&include=seasons"

response = requests.get(url)
data = response.json()
filepath = r"..\data\sportmonks\seasons_raw.json"
with open(filepath, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)