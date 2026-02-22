# Soccer Model — Analiz Özeti

**Son Güncelleme:** Şubat 2026
**Proje:** Türkiye Süper Lig Maç Tahmin Modeli
**Versiyon:** TEST_2 (4 model, 40 feature)
**Durum:** Phase 1 tamamlandı, Phase 2 planlanıyor

---

## Hızlı Değerlendirme

| Alan | Puan | Açıklama |
|------|------|----------|
| **Mimari** | 8/10 | 4 bağımsız XGBoost model, FastAPI REST API, Docker deployment |
| **Feature Engineering** | 8/10 | 40 feature: ELO, form, H2H, Poisson, gol istatistik |
| **Model Eğitimi** | 7.5/10 | Doğru objective'ler, class weighting, early stopping |
| **Validasyon** | 8/10 | 15-fold walk-forward CV (sezon bazlı) + holdout set |
| **Değerlendirme** | 8/10 | Accuracy, LogLoss, F1, AUC, MAE + feature importance |
| **Production** | 8/10 | Docker, FastAPI, lifespan startup, <100ms inference |
| **İyileştirme Potansiyeli** | 7/10 | Ensemble, Optuna tuning, fixture congestion, injury agent |

**Genel Skor: 8/10** — Sağlam altyapı, Phase 2 ile daha da güçlendirilebilir.

---

## Güncel Performans Metrikleri

### Holdout Test Set (80/20, kronolojik)

| Model | Metrik | Baseline (7 feat) | Improved (40 feat) | Delta |
|-------|--------|--------------------|---------------------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Result | Weighted F1 | 0.4713 | **0.5076** | **+3.6%** |
| Over 2.5 | Accuracy | 0.5364 | **0.5562** | **+2.0%** |
| Over 2.5 | ROC AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

### Walk-Forward Cross Validation (15 fold)

| Model | Ortalama | ± Std |
|-------|----------|-------|
| Result Accuracy | 0.4585 | 0.032 |
| Result Log Loss | 1.0287 | 0.028 |
| Over 2.5 Accuracy | 0.5378 | 0.027 |
| Over 2.5 AUC | 0.5533 | 0.031 |
| Home Goals MAE | 0.9668 | 0.042 |
| Away Goals MAE | 0.8465 | 0.040 |

---

## Mevcut Durum — Ne Var, Ne Yok

### ✅ Mevcut (Tamamlandı)
- ✅ 40 feature (ELO, form multi-window, H2H, Poisson, gol stats, consistency)
- ✅ Dinamik K-factor ELO sistemi (goal diff bazlı)
- ✅ Walk-Forward CV (15 fold, sezon bazlı)
- ✅ Feature importance analizi (4 model)
- ✅ Baseline vs Improved karşılaştırma (JSON rapor)
- ✅ Pipeline automation (`pipeline.py` — 7 adım)
- ✅ Data validation (null, range, duplicate kontrol)
- ✅ Test suite (25 test, pytest)
- ✅ FastAPI + Docker deployment
- ✅ Point-in-time feature hesaplama (data leakage yok)
- ✅ Chronological train/test split

### ❌ Eksik / Planlanan
- ❌ Ensemble/Stacking (goals → meta-learner)
- ❌ Optuna hyperparameter tuning (Bayesian)
- ❌ Home/Away split istatistikleri
- ❌ Fixture congestion (gün sayısı)
- ❌ SHAP explanations
- ❌ Injury/lineup agent layer
- ❌ LightGBM / CatBoost benchmark

---

## Veri Profili

| Metrik | Değer |
|--------|-------|
| Toplam maç | 6,319 |
| Sezon | 20 (2005/06 – 2025/26) |
| Tarih aralığı | 2006-08-04 → 2026-02-02 |
| Feature sayısı | 40 (result), 33 (goals), 34 (over25) |
| Aktif takım | 18 |
| Tarihsel takım | 49 |
| Home Win | 2,888 (%45.7) |
| Draw | 1,624 (%25.7) |
| Away Win | 1,807 (%28.6) |

---

## Feature Importance — Top 5

| Result Model | Home Goals | Away Goals | Over 2.5 |
|-------------|------------|------------|----------|
| elo_diff (10.6%) | elo_diff (11.7%) | elo_diff (6.4%) | elo_diff_abs (4.0%) |
| ppg_diff (5.4%) | ppg_diff (6.7%) | ppg_diff (4.2%) | elo_diff (3.9%) |
| elo_diff_abs (3.8%) | elo_diff_abs (3.8%) | home_avg_conceded (3.6%) | h2h_away_wins (3.2%) |
| home_gd (2.8%) | home_goals_pg (3.4%) | home_form_last2 (3.5%) | pois_home_p1 (3.2%) |
| home_form_last2 (2.7%) | away_ppg (3.1%) | away_goals_pg (3.4%) | away_form_last3 (3.2%) |

**Gözlemler:**
- `elo_diff` tüm modellerde dominant feature
- `ppg_diff` ikinci en güçlü sinyal
- Poisson ve H2H features Over 2.5 modelinde özellikle etkili
- Form features (last2) kısa vadeli momentum yakalıyor

---

## Mimari

```
Pipeline (python pipeline.py):
  seasons_merge → elo_update → latest_elo → training_2 → merge_datasets → validation → train

API (uvicorn app.main:app):
  Startup: 4 model + veri yükleme (lifespan)
  ├── GET  /health     → 18 takım, model durumu
  ├── GET  /teams      → team_id + name listesi
  └── POST /predict    → 40 feature hesapla → 4 model predict → JSON response

Docker: docker-compose up --build → port 8000
```

---

## Phase 2 Yol Haritası

| Sıra | Görev | Beklenen Katkı | Efor | Öncelik |
|------|-------|---------------|------|---------|
| 1 | Home/Away split stats | +1-2% | 3h | 🔴 HIGH |
| 2 | Fixture congestion | +0.5-1% | 2h | 🔴 HIGH |
| 3 | Optuna tuning | +1-3% | 8h | 🟡 MEDIUM |
| 4 | Ensemble/Stacking | +2-4% | 12h | 🟡 MEDIUM |
| 5 | SHAP explanations | interpretability | 4h | 🟢 LOW |
| 6 | LightGBM benchmark | +0-2% | 6h | 🟢 LOW |
| 7 | Injury agent layer | +3-5% | 20h | 🟢 LOW |

**Toplam Phase 2:** ~55 saat, +5-12% accuracy potansiyeli

---

## Risk Değerlendirmesi

| Risk | Olasılık | Etki | Mitigasyon |
|------|----------|------|-----------|
| Yeni featurelar yardımcı olmaz | DÜŞÜK | ORTA | Walk-forward CV ile ablasyon testi |
| Overfit (fazla feature) | DÜŞÜK | YÜKSEK | CV std dev izleme, regularization |
| Data leakage | ÇOK DÜŞÜK | KRİTİK | Point-in-time hesaplama ✅ |
| Inference latency artışı | DÜŞÜK | DÜŞÜK | <100ms mevcut, caching eklenebilir |

---

## Doküman Yapısı

| Dosya | İçerik |
|-------|--------|
| [README.md](README.md) | Proje genel bakış, kurulum, API |
| [PROJECT_INTRO.md](PROJECT_INTRO.md) | Teknik detaylar, pipeline, features |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | 1 sayfa performans özeti |
| [IMPROVEMENTS.md](IMPROVEMENTS.md) | Tamamlanan + planlanan iyileştirmeler |
| [MISSING_FEATURES.md](MISSING_FEATURES.md) | Eksik feature listesi |
| **ANALYSIS_SUMMARY.md** (bu dosya) | Executive summary |
| [MODEL_IMPROVEMENT_ANALYSIS.md](MODEL_IMPROVEMENT_ANALYSIS.md) | Detaylı teknik analiz (arşiv) |
| [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) | Kod örnekleri (arşiv) |

---

**Analiz:** Şubat 2026 | **Model:** TEST_2 | **Git Branch:** feature/improved-models
