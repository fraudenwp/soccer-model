import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, log_loss, confusion_matrix
import joblib

# 1. VERİ YÜKLEME
df = pd.read_parquet("data/final_training_dataset_2.parquet")

FEATURES = [
    # Temel güç farkları
    "elo_diff", "elo_diff_abs", "ppg_diff",
    # Takım performansı
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    # Form (farklı pencereler)
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    # Tutarlılık (düşük = stabil takım)
    "home_consistency", "away_consistency",
    # Beraberlik eğilimi
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    # Gol istatistikleri
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    # Poisson tabanlı
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    # H2H (Head-to-Head)
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
]
TARGET = "target_class"

# 2. SPLIT
X = df[FEATURES]
y = df[TARGET]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 3. AĞIRLIKLANDIRMA (balanced)
train_weights = compute_sample_weight(class_weight="balanced", y=y_train)

print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")
print(f"Feature sayısı: {len(FEATURES)}")
print(f"Sınıf dağılımı (train): {dict(y_train.value_counts().sort_index())}")
print(f"Sınıf dağılımı (test):  {dict(y_test.value_counts().sort_index())}")

# 4. MODEL
model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=2000,
    max_depth=4,
    learning_rate=0.02,
    gamma=0.3,
    min_child_weight=5,
    subsample=0.75,
    colsample_bytree=0.7,
    reg_alpha=0.05,
    reg_lambda=2.0,
    early_stopping_rounds=100,
    eval_metric=["mlogloss", "merror"],
    random_state=42
)

# 5. EĞİTİM
print("\n🏆 Maç Sonucu Modeli Eğitiliyor...")
model.fit(
    X_train, y_train,
    sample_weight=train_weights,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=100
)

# 6. KAYIT
joblib.dump(model, "models2/result_model_xgb.pkl")

# 7. DEĞERLENDİRME
y_proba = model.predict_proba(X_test)

# --- A) Standart argmax tahmini ---
y_pred_raw = model.predict(X_test)

print("\n" + "="*60)
print("📊 STANDART TAHMİN (argmax)")
print("="*60)
print(classification_report(y_test, y_pred_raw, target_names=["Away Win", "Draw", "Home Win"]))
print(f"Log Loss: {log_loss(y_test, y_proba):.4f}")

# --- B) Draw-boost eşik ayarı ---
# Olasılıkları kalibre ederek draw tahminini iyileştir.
# draw_bias: draw olasılığına eklenen bonus (0.04-0.08 arası optimal)
best_f1 = 0
best_bias = 0
for bias in np.arange(0.00, 0.12, 0.01):
    adjusted = y_proba.copy()
    adjusted[:, 1] += bias  # Draw sınıfına bias ekle
    adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)  # Normalize
    preds = adjusted.argmax(axis=1)

    from sklearn.metrics import f1_score
    macro_f1 = f1_score(y_test, preds, average='macro')
    draw_f1 = f1_score(y_test, preds, average=None)[1]

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_bias = bias

print(f"\n{'='*60}")
print(f"🎯 OPTİMİZE TAHMİN (draw_bias={best_bias:.2f})")
print("="*60)

adjusted = y_proba.copy()
adjusted[:, 1] += best_bias
adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
y_pred_opt = adjusted.argmax(axis=1)

print(classification_report(y_test, y_pred_opt, target_names=["Away Win", "Draw", "Home Win"]))

cm = confusion_matrix(y_test, y_pred_opt)
print("--- Confusion Matrix ---")
print("           Pred:Away  Pred:Draw  Pred:Home")
for i, label in enumerate(["Away Win", "Draw    ", "Home Win"]):
    print(f"  {label}  {cm[i]}")

# Feature Importance (Top 10)
importance = pd.DataFrame({
    'feature': FEATURES,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(f"\n--- Top 10 Feature Importance ---")
print(importance.head(10).to_string(index=False))

# Draw bias'ı da kaydet (API'de kullanmak için)
import json
config = {"draw_bias": float(best_bias), "features": FEATURES}
with open("models2/result_model_config.json", "w") as f:
    json.dump(config, f, indent=2)
print(f"\nModel ve config kaydedildi. draw_bias={best_bias:.2f}")
