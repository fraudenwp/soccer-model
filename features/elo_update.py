import pandas as pd
import json, os


PATH = r"..\data\sportmonks\seasonal_processed"
SEASON_FILES = [file for file in os.listdir(PATH) if file.endswith("parquet")]
SEASON_FILES = SEASON_FILES[1:] # skip first season, used in initial elo calculation.

INITIAL_ELO_PATH = r"..\data\initial_elo.parquet"

K = 20
HOME_ADV = 200

def expected_score(elo_a, elo_b):
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))

def actual_score(goals_a, goals_b):
    if goals_a > goals_b:
        return 1.0, 0.0
    elif goals_a < goals_b:
        return 0.0, 1.0
    else:
        return 0.5, 0.5
    
def process_season(df_matches, elo_dict):
    df_matches = df_matches.sort_values("date")
    
    records = []

    for _, row in df_matches.iterrows():
        h, a = row.home_id, row.away_id

        elo_h = elo_dict.get(h, 1500)
        elo_a = elo_dict.get(a, 1500)

        exp_h = expected_score(elo_h + HOME_ADV, elo_a)
        exp_a = 1 - exp_h

        act_h, act_a = actual_score(row.home_goals, row.away_goals)

        elo_h_new = elo_h + K * (act_h - exp_h)
        elo_a_new = elo_a + K * (act_a - exp_a)

        elo_dict[h] = elo_h_new
        elo_dict[a] = elo_a_new

        records.append({
            "season_id": row.season_id,
            "fixture_id": row.fixture_id,
            "home_id": h,
            "away_id": a,
            "home_elo_before": elo_h,
            "away_elo_before": elo_a,
            "home_elo_after": elo_h_new,
            "away_elo_after": elo_a_new
        })
    
    return elo_dict, records

df_initial = pd.read_parquet(INITIAL_ELO_PATH)
elo_current = dict(zip(df_initial.participant_id, df_initial.initial_elo))

all_records = []

for season in SEASON_FILES:
    file_path = os.path.join(PATH, season)
    df_season = pd.read_parquet(file_path)

    elo_current, season_records = process_season(df_season, elo_current)
    all_records.extend(season_records)

df_match_elo = pd.DataFrame(all_records)
df_match_elo.to_parquet("../data/elo_updated.parquet", index=False)