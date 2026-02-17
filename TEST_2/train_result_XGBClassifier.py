import pandas as pd
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, log_loss
import joblib

# 1. VERİ YÜKLEME
df = pd.read_parquet("data/final_training_dataset.parquet")

FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
    # Poisson featurelarını buraya eklemeniz şiddetle tavsiye edilir:
    # "pois_home", "pois_draw", "pois_away"
]
TARGET = "target_class"

# 2. SPLIT
X = df[FEATURES]
y = df[TARGET]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 3. AĞIRLIKLANDIRMA
# Beraberlik (1) sınıfı için modelin dikkatini artırır.
train_weights = compute_sample_weight(class_weight="balanced", y=y_train)

# 4. MODEL (Meta-Agent)
model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=1500,       # Early stopping olduğu için yüksek verebiliriz
    max_depth=3,             # Sığ ağaç (Overfitting düşmanı)
    learning_rate=0.01,      # Yavaş ve emin adımlarla öğrenme
    gamma=1.0,               # Gereksiz dallanmayı budama
    subsample=0.7,           # Verinin %70'ini kullan (Rastgelelik)
    colsample_bytree=0.7,    # Özelliklerin %70'ini kullan
    reg_alpha=0.1,           # L1 Regularization
    early_stopping_rounds=50, # İlerleme durursa kes
    eval_metric=["mlogloss", "merror"],
    random_state=42
)

# 5. EĞİTİM
print("🏆 Maç Sonucu Modeli Eğitiliyor...")
model.fit(
    X_train, y_train, 
    sample_weight=train_weights, 
    eval_set=[(X_train, y_train), (X_test, y_test)], 
    verbose=100
)

# 6. KAYIT VE ANALİZ
joblib.dump(model, "models2/result_model_xgb.pkl")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

print("\n--- Sınıflandırma Raporu ---")
print(classification_report(y_test, y_pred))
print(f"Log Loss: {log_loss(y_test, y_proba):.4f}")