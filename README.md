# ⚽ Futbol Maçı Tahmin Modeli - Docker API

**XGBoost** tabanlı, **pruned features** ve **stacking ensemble** kullanan Türkiye Süper Lig maç tahmin sistemi. 20 sezon verisiyle (2005/06 – 2025/26) eğitilmiş 5 model (cascade mimari), **FastAPI REST servisi** olarak sunulmaktadır. Phase 3: SHAP explanations, LightGBM/CatBoost benchmark, feature pruning, probability calibration tamamlandı.

---

## 🚀 Hızlı Başlangıç

### Docker ile
```bash
docker-compose up --build
# Swagger UI: http://localhost:8000/docs
```

### Docker olmadan (Python 3.11+)
```bash
pip install -r requirements.txt
pip-compile --no-emit-index-url requirements.in
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 📊 API Endpoint'leri

### `GET /health`
```json
{"status": "ok", "models_loaded": true, "active_teams": 18}
```

### `GET /teams`
Tahmin yapılabilen 18 Süper Lig takımını döner.

### `POST /predict`
```json
// Request
{"home_team_id": 34, "away_team_id": 88}

// Response
{
  "home_team_id": 34,
  "away_team_id": 88,
  "p_home_win": 0.3812,
  "p_draw": 0.3162,
  "p_away_win": 0.3026,
  "home_goals": 2.11,
  "away_goals": 0.83,
  "p_over_2_5": 0.607,
  "features_used": { "elo_diff": 406.13, "ppg_diff": 1.45, ... }
}
```

| Status | Açıklama |
|--------|----------|
| **200** | Başarılı tahmin |
| **400** | Aynı takım seçildi |
| **404** | Takım ID bulunamadı |
| **422** | Takım hiç maç oynamadı |

---

## 🧠 Modeller

Stacking Ensemble — 5 XGBoost model (cascade mimari):

| Model | Hedef | Features | Layer | Çıktı |
|-------|-------|----------|-------|-------|
| **home_goals_model** | Ev gol | 36 | Base | Poisson regresyon |
| **away_goals_model** | Dep. gol | 36 | Base | Poisson regresyon |
| **result_model** | Maç sonucu | 28 (25+3 meta) | Stacked | P(Away/Draw/Home) |
| **over25_model** | Over/Under 2.5 | 26 (23+3 meta) | Stacked | P(Over 2.5) |
| **meta_result_model** | Sonuç (yedek) | 28 | Stacked | Fallback |

### Model Performansı

| Model | Metrik | Baseline (7 feat) | Phase 2 (56 feat, stacking) | Walk-Forward CV |
|-------|--------|--------------------|------------------------------|------------------|
| Result | Accuracy | 0.4707 | **0.50** | 0.4758 ± 0.038 |
| Result | Log Loss | 1.0575 | **1.0027** | 1.0266 ± 0.031 |
| Over 2.5 | AUC | 0.5731 | **0.5781** | 0.5574 ± 0.028 |
| Home Goals | MAE | 0.9866 | **0.9715** | 0.9639 ± 0.044 |
| Away Goals | MAE | 0.8731 | **0.8710** | 0.8458 ± 0.040 |

### Eğitim Verisi
- **6,319 maç**, 20 sezon (2005/06 – 2025/26)
- **49 takım** (tarihsel), 18 aktif (güncel sezon)
- Kronolojik train/test split + 15-fold walk-forward CV
- Optuna Bayesian tuning: 260 trial

---

## 🔧 Feature Seti (56 adet + 3 meta)

| Kategori | Features |
|----------|----------|
| **ELO** | `elo_diff`, `elo_diff_abs` |
| **Performans** | `ppg_diff`, `home_ppg`, `away_ppg`, `home_gd_per_game`, `away_gd_per_game` |
| **Form (çoklu pencere)** | `home/away_form_last5`, `home/away_form_last3`, `home/away_form_last2` |
| **Tutarlılık** | `home/away_consistency` (std dev) |
| **Beraberlik** | `home/away_draw_rate`, `combined_draw_rate` |
| **Gol istatistikleri** | `home/away_goals_per_game`, `home/away_conceded_per_game` |
| **Son 5 gol ortalaması** | `home/away_avg_goals_last5`, `home/away_avg_conceded_last5` |
| **Poisson** | `pois_home_p0`, `pois_away_p0`, `pois_home_p1`, `pois_away_p1`, `pois_draw_prob`, `expected_total_goals` |
| **H2H** | `h2h_matches`, `h2h_home/away_wins`, `h2h_draws`, `h2h_home_win_rate`, `h2h_draw_rate`, `h2h_home/away_goals_avg` |
| **Venue-Split (Phase 2)** | `home_home_ppg`, `away_away_ppg`, `venue_ppg_diff`, ... (9 adet) |
| **Fixture Congestion (Phase 2)** | `home_days_rest`, `away_days_rest`, `rest_diff` |
| **Meta-Features (Stacking)** | `pred_home_goals`, `pred_away_goals`, `pred_total_goals` |

### ELO Sistemi
- **Dinamik K-factor**: K=20 (1 gol fark), K=30 (2 gol), K=35+ (3+ gol)
- **Sezon başı mean reversion**: Her sezon ELO'lar %25 oranında 1500'e çekilir
- **Yeni takımlar**: 1400 ile başlar
- **Ev avantajı**: Training'de +200 ELO home advantage

---

## 📁 Proje Yapısı

```
soccer-model/
├── app/                           # FastAPI uygulaması
│   ├── main.py                    # Startup, lifespan, routers
│   ├── config.py                  # Path konfigürasyonu
│   ├── state.py                   # Global state dict
│   ├── models/schemas.py          # Pydantic request/response
│   ├── routes/
│   │   ├── health.py              # GET /health
│   │   ├── teams.py               # GET /teams
│   │   └── predict.py             # POST /predict
│   └── utils/
│       ├── features.py            # Feature assembly (56 feat + stacking)
│       └── loaders.py             # Model & data loaders
├── features/                      # Veri pipeline scriptleri
│   ├── elo_update.py              # Dinamik ELO hesaplama
│   ├── latest_elo.py              # Güncel ELO export
│   ├── training_2.py              # Rolling feature engineering
│   ├── merge_datasets.py          # V1+V2 merge
│   ├── data_validation.py         # Veri kalite kontrol
│   ├── seasons_merge.py           # Sezon birleştirme
│   └── ...
├── models2/                       # Stacking ensemble modelleri (5x .pkl)
├── data/                          # Parquet/JSON veri dosyaları
├── analysis/                      # Analiz & karşılaştırma
│   ├── compare_baseline_vs_improved.py
│   ├── walk_forward_cv.py
│   ├── feature_importance.py
│   ├── optuna_tuning.py
│   └── results/                   # JSON/CSV/PNG çıktılar
├── tests/                         # Unit & integration testler
│   ├── test_elo.py                # 17 ELO unit test
│   └── test_data_validation.py    # 8 veri kalite testi
├── config.py                      # Merkezi config (paths, params, features)
├── pipeline.py                    # CLI pipeline orchestrator
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements.in
```

---

## 🔄 Pipeline

```bash
# Tüm pipeline'ı çalıştır
python pipeline.py

# Belirli adımdan başla
python pipeline.py --from-step 3

# Sadece belirli bir adım
python pipeline.py --step 5

# Adımları listele
python pipeline.py --list

# Sadece model eğitimi
python pipeline.py --train
```

Pipeline adımları: seasons_merge → elo_update → latest_elo → training_2 → merge_datasets → data_validation → [tune] → ensemble

---

## 🧪 Testler

```bash
python -m pytest tests/ -v
# 25 test: 17 ELO + 8 veri validasyon
```

---

## 📡 Client Örnekleri

### Python
```python
import requests

r = requests.post("http://localhost:8000/predict", json={
    "home_team_id": 34,  # Galatasaray
    "away_team_id": 88   # Fenerbahçe
})
p = r.json()
print(f"Ev: {p['p_home_win']:.0%} | Beraberlik: {p['p_draw']:.0%} | Dep: {p['p_away_win']:.0%}")
print(f"Skor: {p['home_goals']:.1f} - {p['away_goals']:.1f} | Over 2.5: {p['p_over_2_5']:.0%}")
```

### JavaScript
```javascript
const r = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ home_team_id: 34, away_team_id: 88 })
});
const data = await r.json();
```

---

## 🐳 Docker

- **Base Image**: `python:3.11-slim`
- **Health Check**: `/health` endpoint'i periodik kontrol
- **Non-root user** ile çalışır
- **Volume mounts**: Veri dosyaları live update

---

## 🚦 Sistem Gereksinimleri

| Bileşen | Minimum | Önerilen |
|---------|---------|----------|
| Docker | 20.10 | 27.0+ |
| RAM | 2 GB | 4 GB |
| Disk | 2 GB | 5 GB |

Yanıt süreleri: `/health` < 1ms, `/predict` 10-50ms

---

**Son Güncelleme**: Şubat 2026
**Model Sürümü**: v3.1 (pruned features, stacking ensemble, Optuna, SHAP, LightGBM/CatBoost benchmark)
**XGBoost**: 3.x
