import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, log_loss
import joblib

# 1. VERİ VE ALT MODELLERİ YÜKLE
print("🔄 Veri ve Seviye-0 (Alt) Modeller Yükleniyor...")
df = pd.read_parquet("data/final_training_dataset.parquet")

home_goals_model = joblib.load("models2/home_goals_model_xgb.pkl")
away_goals_model = joblib.load("models2/away_goals_model_xgb.pkl")

# Alt modellerin eğitildiği orijinal özellikler
BASE_FEATURES = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
]

# 2. GOL TAHMİNLERİNİ ÜRET VE VERİYE EKLE (FEATURE ENGINEERING)
print("🤖 Gol Modelleri Tahmin Üretiyor...")

# XGBRegressor (count:poisson) modellerimiz direkt beklenen gol sayısını verir (Örn: 1.45 gol)
df["pred_home_goals"] = home_goals_model.predict(df[BASE_FEATURES])
df["pred_away_goals"] = away_goals_model.predict(df[BASE_FEATURES])

# Meta-Agent için en kritik yeni özellik: Tahmini Gol Farkı
df["pred_goal_diff"] = df["pred_home_goals"] - df["pred_away_goals"]

# 3. YENİ BİRLEŞTİRİLMİŞ (META) VERİ SETİNİ HAZIRLA
META_FEATURES = BASE_FEATURES + ["pred_home_goals", "pred_away_goals", "pred_goal_diff"]
TARGET = "target_class"

# Zamansal Split (Geçmiş %80 ile eğit, Gelecek %20'yi tahmin et)
split = int(len(df) * 0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

X_train = train[META_FEATURES]
y_train = train[TARGET]
X_test = test[META_FEATURES]
y_test = test[TARGET]

# Sınıf Dengesizliği Çözümü (Beraberlikleri yakalamak için)
train_weights = compute_sample_weight(class_weight="balanced", y=y_train)

# 4. META-AGENT (PATRON) MODELİNİ KUR
# Alt modellerin hatalarını düzeltecek nihai karar verici
meta_model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=1000,
    max_depth=3,             # Kararlar basit ve net olmalı
    learning_rate=0.01,      # Acele etmeden, sindirerek öğren
    gamma=1.0,               # Gürültüyü filtrele
    subsample=0.7,
    colsample_bytree=0.8,    # Artık daha çok sütunumuz var, biraz artırabiliriz
    reg_alpha=0.1,
    early_stopping_rounds=50,
    eval_metric=["mlogloss", "merror"],
    random_state=42
)

# 5. META-AGENT'I EĞİT
print("🏆 Meta-Agent (Patron) Eğitiliyor...")
meta_model.fit(
    X_train, y_train, 
    sample_weight=train_weights, 
    eval_set=[(X_train, y_train), (X_test, y_test)], 
    verbose=100
)

# 6. SONUÇLARI DEĞERLENDİR VE KAYDET
joblib.dump(meta_model, "models2/meta_result_model_xgb.pkl")
print("✅ Meta-Agent kaydedildi (models2/meta_result_model_xgb.pkl)")

y_pred = meta_model.predict(X_test)
y_proba = meta_model.predict_proba(X_test)

print("\n" + "="*40)
print(" 👑 META-AGENT SINIFLANDIRMA RAPORU")
print("="*40)
print(classification_report(y_test, y_pred))
print(f"Log Loss: {log_loss(y_test, y_proba):.4f}")

# Hangi özelliklere daha çok önem verdiğini görelim (Feature Importance)
importance_df = pd.DataFrame({
    'Feature': META_FEATURES,
    'Importance': meta_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\n📊 Meta-Agent İçin En Önemli Özellikler:")
print(importance_df.head(5).to_string(index=False))