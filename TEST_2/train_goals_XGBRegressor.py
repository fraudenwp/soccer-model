import pandas as pd
from xgboost import XGBRegressor
import joblib
from sklearn.metrics import mean_absolute_error

# 1. VERİ YÜKLEME VE HAZIRLIK
df = pd.read_parquet("data/final_training_dataset.parquet")

FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
    # Eğer Poisson Agent featurelarını eklediyseniz buraya ekleyin:
    # "pois_home", "pois_away" 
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
    objective='count:poisson', # Gol sayıları için en iyi matematiksel altyapı
    n_estimators=1000,
    max_depth=4,             # Derinlik düşürüldü (Overfit önlemi)
    learning_rate=0.02,
    subsample=0.7,
    colsample_bytree=0.7,
    early_stopping_rounds=50,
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
    n_estimators=1000,
    max_depth=4,
    learning_rate=0.02,
    subsample=0.7,
    colsample_bytree=0.7,
    early_stopping_rounds=50,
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

# Basit Başarı Kontrolü
h_pred = home_model.predict(X_test)
a_pred = away_model.predict(X_test)
print(f"\nHome MAE: {mean_absolute_error(test['home_goals'], h_pred):.4f}")
print(f"Away MAE: {mean_absolute_error(test['away_goals'], a_pred):.4f}")