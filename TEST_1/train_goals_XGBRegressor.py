import pandas as pd
from xgboost import XGBRegressor
import joblib

df = pd.read_parquet("data/final_training_dataset.parquet")
FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
]
TARGET = "target_class"


split = int(len(df)*0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

# Home goals
home_model = XGBRegressor(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05
)
home_model.fit(train[FEATURES], train["home_goals"])

# Away goals
away_model = XGBRegressor(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05
)
away_model.fit(train[FEATURES], train["away_goals"])

joblib.dump(home_model, "models1/home_goals_model_xgb.pkl")
joblib.dump(away_model, "models1/away_goals_model_xgb.pkl")