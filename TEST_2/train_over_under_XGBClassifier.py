import pandas as pd
from xgboost import XGBClassifier
import joblib
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np

# 1. VERİ HAZIRLIĞI
df = pd.read_parquet("data/final_training_dataset.parquet")

FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
    # "pois_home", "pois_away" # Varsa ekleyin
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

# Class Weight Hesaplama (Otomatik Dengeleme)
# Alt/Üst oranı genelde yakındır ama garantiye alalım.
ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)

# 3. MODEL
model = XGBClassifier(
    n_estimators=1000,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.7,
    colsample_bytree=0.7,
    scale_pos_weight=ratio, # Dengesizlik varsa düzeltir
    early_stopping_rounds=50,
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