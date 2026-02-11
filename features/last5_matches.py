import pandas as pd
import json, os


PATH = r"..\data\sportmonks\seasonal_processed\season_2025_2026_matches.parquet"
SAVE_PATH = r"..\data\form\recent_form.parquet"

df = pd.read_parquet(PATH)
df["date"] = pd.to_datetime(df["date"])

home_df = df[["date", "home_id", "home_goals", "away_goals"]].rename(columns={"home_id": "team_id", "home_goals": "goals_for", "away_goals": "goals_against"})
home_df["is_home"] = True
away_df = df[["date", "away_id", "away_goals", "home_goals"]].rename(columns={"away_id": "team_id", "away_goals": "goals_for", "home_goals": "goals_against"})
away_df["is_home"] = False

df_matches = pd.concat([home_df, away_df])
df_matches.sort_values(by=["team_id", "date"], ascending=[True, False])

def get_result(row):
    if row["goals_for"] > row["goals_against"]: return "W"
    elif row["goals_for"] < row["goals_against"]: return "L"
    else: return "D"
    
def get_points(row):
    if row["goals_for"] > row["goals_against"]: return 3
    elif row["goals_for"] == row["goals_against"]: return 1
    return 0
    
df_matches["last5_results"] = df_matches.apply(get_result, axis=1)
df_matches["last5_points"] = df_matches.apply(get_points, axis=1)

def calculate_general_stats(x):
    last_5 = x.head(5)
    return pd.Series({
        "last5_results": list(last_5["last5_results"]),
        "form_win_rate_5": (last_5["last5_results"] == "W").mean(),
        "form_points_std_5": last_5["last5_points"].std(0).fillna(0),
        "overall_goals_for_avg5": last_5["goals_for"].mean(),
        "overall_goals_against_avg5": last_5["goals_against"].mean()
    })

recent_form = df_matches.groupby("team_id").apply(calculate_general_stats).reset_index()
# recent_form = df_matches.groupby("team_id")["last5_results"].apply(lambda x: list(x)[:5]).reset_index()
# recent_form.columns = ["team_id", "last5_results"]

home_perf = df_matches[df_matches["is_home"]].groupby("team_id").head(5).groupby("team_id").agg(
    home_form_points = ("last5_points", "sum"),
    home_goals_avg5 = ("goals_for", "mean"),
    home_goals_against_avg5=("goals_against", "mean")
).reset_index()

away_perf = df_matches[~df_matches["is_home"]].groupby("team_id").head(5).groupby("team_id").agg(
    away_form_points = ("last5_points", "sum"),
    away_goals_avg5 = ("goals_for", "mean"),
    away_goals_against_avg5=("goals_against", "mean") # EV SAVUNMA
).reset_index()

final_df = recent_form.merge(home_perf, on="team_id", how="left")
final_df = final_df.merge(away_perf, on="team_id", how="left")
final_df = final_df.fillna(0) # no away or home matches filled with 0


final_df.to_parquet(SAVE_PATH, index=False)

