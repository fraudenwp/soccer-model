# Soccer Model — Analiz Özeti

**Son Güncelleme:** Şubat 2026
**Proje:** Türkiye Süper Lig Maç Tahmin Modeli
**Versiyon:** TEST_2 (4 model → stacking ensemble, pruned features)
**Durum:** Phase 3 devam ediyor (4/6 tamamlandı)

---

## Hızlı Değerlendirme

| Alan | Puan | Açıklama |
|------|------|----------|
| **Mimari** | 9/10 | Stacking Ensemble + cascade inference, FastAPI REST API, Docker deployment |
| **Feature Engineering** | 9/10 | 56 feature + venue-split + congestion + meta-features |
| **Model Eğitimi** | 8.5/10 | Optuna Bayesian + stacking + balanced weighting |
| **Validasyon** | 8/10 | 15-fold walk-forward CV (sezon bazlı) + holdout set |
| **Değerlendirme** | 8/10 | Accuracy, LogLoss, F1, AUC, MAE + feature importance + SHAP |
| **Production** | 8/10 | Docker, FastAPI, lifespan startup, <100ms inference |
| **İyileştirme Potansiyeli** | 8/10 | Injury agent, API caching kaldı |

**Genel Skor: 9/10** — Phase 3 devam ediyor: feature pruning + calibration + SHAP + benchmark tamamlandı.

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

### Walk-Forward Cross Validation (15 fold, Optuna params)

| Model | Ortalama | ± Std |
|-------|----------|-------|
| Result Accuracy | 0.4758 | 0.038 |
| Result Log Loss | 1.0266 | 0.031 |
| Result F1 | 0.4780 | 0.036 |
| Over 2.5 Accuracy | 0.5476 | 0.021 |
| Over 2.5 AUC | 0.5574 | 0.028 |
| Home Goals MAE | 0.9639 | 0.044 |
| Away Goals MAE | 0.8458 | 0.040 |

### Ensemble Evaluation (Holdout)

| Model | Metrik | Değer |
|-------|--------|-------|
| Result | Accuracy (stacked, draw_bias=0.03) | 0.50 |
| Result | Log Loss | 1.0027 |
| Over 2.5 | Accuracy | 0.5523 |
| Over 2.5 | AUC | 0.5781 |

---

## Mevcut Durum — Ne Var, Ne Yok

### ✅ Mevcut (Tamamlandı)
- ✅ 56 feature (ELO, form multi-window, H2H, Poisson, gol stats, consistency, venue-split, congestion, meta)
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
- ✅ Ensemble/Stacking cascade (goals → result/over25)
- ✅ Optuna Bayesian tuning (260 trial)
- ✅ Home/Away venue-split istatistikleri (9 feat)
- ✅ Fixture congestion (3 feat)
- ✅ Draw bias optimization
- ✅ Feature selection/pruning (52→25, 43→36, 46→23)
- ✅ Probability calibration analysis (XGBoost already well-calibrated)
- ✅ SHAP explanations (TreeSHAP all 4 models)
- ✅ LightGBM / CatBoost benchmark (XGBoost wins classification, CatBoost wins goals)

### ❌ Eksik / Planlanan
- ❌ Injury/lineup agent layer

---

## Veri Profili

| Metrik | Değer |
|--------|-------|
| Toplam maç | 6,319 |
| Sezon | 20 (2005/06 – 2025/26) |
| Tarih aralığı | 2006-08-04 → 2026-02-02 |
| Feature sayısı | Result: 28 (25 base + 3 meta), Goals: 36, Over25: 26 (23 base + 3 meta) |
| Aktif takım | 18 |
| Tarihsel takım | 49 |
| Home Win | 2,888 (%45.7) |
| Draw | 1,624 (%25.7) |
| Away Win | 1,807 (%28.6) |

---

## Feature Importance — Top 5 (Stacking Ensemble)

### Result Model (after stacking)
| Sıra | Feature | Importance |
|------|---------|------------|
| 1 | elo_diff | 4.6% |
| 2 | pred_away_goals | 2.8% |
| 3 | pred_home_goals | 2.6% |
| 4 | elo_diff_abs | 2.3% |
| 5 | pois_home_p0 | 1.9% |

### Over 2.5 Model
| Sıra | Feature | Importance |
|------|---------|------------|
| 1 | pred_total_goals | 3.0% |
| 2 | elo_diff_abs | 2.6% |
| 3 | away_avg_goals_last5 | 2.5% |
| 4 | away_gd_per_game | 2.4% |
| 5 | rest_diff | 2.4% |

**Gözlemler:**
- `elo_diff` hâlâ dominant feature, ama stacking sonrası importance daha dengeli dağılıyor
- Meta-features (`pred_away_goals`, `pred_home_goals`, `pred_total_goals`) top-5'e girdi — cascade çalışıyor
- Over 2.5 modelinde `rest_diff` (fixture congestion) top-5'te — yeni feature katkı sağlıyor
- Venue-split features (`away_avg_goals_last5`, `away_gd_per_game`) Over 2.5'te etkili

---

## Mimari

```
Pipeline (python pipeline.py):
  seasons_merge → elo_update → latest_elo → training_2 → merge_datasets → validation → [tune] → ensemble

API (uvicorn app.main:app):
  Startup: 5 model + veri yükleme (lifespan)
  ├── GET  /health
  ├── GET  /teams
  └── POST /predict → 52 base feature → goals predict → +3 meta → result/over25 predict

Docker: docker-compose up --build → port 8000
```

---

## Phase 3 Yol Haritası

| Sıra | Görev | Beklenen Katkı | Efor | Öncelik |
|------|-------|---------------|------|--------|
| 1 | ~~Feature selection/pruning~~ | ✅ Tamamlandı | 6h | ✅ DONE |
| 2 | ~~Probability calibration~~ | ✅ Tamamlandı | 4h | ✅ DONE |
| 3 | ~~SHAP explanations~~ | ✅ Tamamlandı | 4h | ✅ DONE |
| 4 | ~~LightGBM / CatBoost benchmark~~ | ✅ Tamamlandı | 6h | ✅ DONE |
| 5 | Injury agent layer | +3-5% | 20h | 🟢 LOW |
| 6 | API caching/batch | latency | 4h | 🟢 LOW |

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

**Analiz:** Şubat 2026 | **Model:** TEST_2 (Stacking Ensemble, Pruned) | **Git Branch:** feature/improved-models
