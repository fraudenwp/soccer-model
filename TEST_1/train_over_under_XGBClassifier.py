import pandas as pd
from xgboost import XGBClassifier
import joblib

df = pd.read_parquet("data/final_training_dataset.parquet")

FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
]
TARGET = "target_class"

df["total_goals"] = df["home_goals"] + df["away_goals"]
df["over25"] = (df["total_goals"] > 2.5).astype(int)

split = int(len(df)*0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

model = XGBClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss"
)

model.fit(train[FEATURES], train["over25"])

joblib.dump(model, "models1/over25_model_xgb.pkl")