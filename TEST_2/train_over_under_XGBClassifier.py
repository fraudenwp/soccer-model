import pandas as pd
from xgboost import XGBClassifier
import joblib
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np

# 1. VERİ HAZIRLIĞI
df = pd.read_parquet("data/final_training_dataset_2.parquet")

FEATURES = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    # H2H
    "h2h_matches", "h2h_home_wins", "h2h_away_wins",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
]

# Hedef Değişkeni Oluştur
df["total_goals"] = df["home_goals"] + df["away_goals"]
df["over25"] = (df["total_goals"] > 2.5).astype(int)

# 2. SPLIT
split = int(len(df) * 0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

X_train = train[FEATURES]
y_train = train["over25"]
X_test = test[FEATURES]
y_test = test["over25"]

ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)

# 3. MODEL
model = XGBClassifier(
    n_estimators=1500,
    max_depth=4,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    scale_pos_weight=ratio,
    early_stopping_rounds=80,
    eval_metric="logloss",
    random_state=42
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=100
)

# 4. KAYIT VE METRİKLER
joblib.dump(model, "models2/over25_model_xgb.pkl")

preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print(f"\nAccuracy: {accuracy_score(y_test, preds):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, probs):.4f}")
