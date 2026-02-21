import pandas as pd
from xgboost import XGBRegressor
import joblib
from sklearn.metrics import mean_absolute_error

# 1. VERİ YÜKLEME VE HAZIRLIK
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
    "expected_total_goals",
    # H2H
    "h2h_matches", "h2h_home_wins", "h2h_away_wins",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
]

# 2. SPLIT (ZAMANSAL AYRIM)
split = int(len(df) * 0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

X_train = train[FEATURES]
X_test = test[FEATURES]

# --- HOME GOALS MODEL ---
print("🏠 Ev Sahibi Gol Modeli Eğitiliyor...")
home_model = XGBRegressor(
    objective='count:poisson',
    n_estimators=1500,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.7,
    min_child_weight=7,
    reg_lambda=1.0,
    early_stopping_rounds=80,
    random_state=42
)

home_model.fit(
    X_train, train["home_goals"],
    eval_set=[(X_test, test["home_goals"])],
    verbose=100
)

# --- AWAY GOALS MODEL ---
print("\n✈️ Deplasman Gol Modeli Eğitiliyor...")
away_model = XGBRegressor(
    objective='count:poisson',
    n_estimators=1500,
    max_depth=5,
    learning_rate=0.01,
    subsample=0.8,
    colsample_bytree=0.7,
    min_child_weight=3,
    reg_lambda=1.0,
    early_stopping_rounds=80,
    random_state=42
)

away_model.fit(
    X_train, train["away_goals"],
    eval_set=[(X_test, test["away_goals"])],
    verbose=100
)

# 3. KAYIT VE KONTROL
joblib.dump(home_model, "models2/home_goals_model_xgb.pkl")
joblib.dump(away_model, "models2/away_goals_model_xgb.pkl")

h_pred = home_model.predict(X_test)
a_pred = away_model.predict(X_test)
print(f"\nHome MAE: {mean_absolute_error(test['home_goals'], h_pred):.4f}")
print(f"Away MAE: {mean_absolute_error(test['away_goals'], a_pred):.4f}")
