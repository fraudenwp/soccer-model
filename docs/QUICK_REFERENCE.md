# Quick Reference - Model Durum ve Performans Özeti

> **Son Güncelleme:** Şubat 2026 — Phase 3 devam ediyor (feature pruning + SHAP + benchmark tamamlandı).

## Güncel Model Durumu

| Model | Feature | Output | Layer | Durum |
|-------|---------|--------|-------|-------|
| **Home Goals** | 36 feature | Tahmini gol (Poisson) | Base | ✅ Aktif |
| **Away Goals** | 36 feature | Tahmini gol (Poisson) | Base | ✅ Aktif |
| **Result** | 28 feature (25+3 meta) | P(Home/Draw/Away) | Stacked | ✅ Aktif |
| **Over/Under** | 26 feature (23+3 meta) | P(Over/Under 2.5) | Stacked | ✅ Aktif |

## 56 Feature Kategorileri

| Kategori | Adet | Örnekler |
|----------|------|----------|
| ELO | 2 | `elo_diff`, `elo_diff_abs` |
| Performans | 5 | `ppg_diff`, `home_ppg`, `home_gd_per_game` |
| Form (multi-window) | 6 | `home_form_last5`, `home_form_last3`, `home_form_last2` |
| Tutarlılık | 2 | `home_consistency`, `away_consistency` |
| Beraberlik oranı | 3 | `home_draw_rate`, `away_draw_rate`, `combined_draw_rate` |
| Gol istatistik | 8 | `home_goals_per_game`, `home_avg_goals_last5` ... |
| Poisson | 6 | `pois_home_p0`, `pois_draw_prob`, `expected_total_goals` |
| Head-to-Head | 8 | `h2h_home_wins`, `h2h_draw_rate`, `h2h_home_goals_avg` |
| Venue-Split (Phase 2) | 9 | `home_home_ppg`, `away_away_ppg`, `venue_ppg_diff` |
| Fixture Congestion (Phase 2) | 3 | `home_days_rest`, `away_days_rest`, `rest_diff` |
| Meta-Features (Phase 2) | 3 | `pred_home_goals`, `pred_away_goals`, `pred_total_goals` |

## Performans Metrikleri

### Baseline (7 feat) → Improved (40 feat)

| Model | Metrik | Baseline | Improved | Delta |
|-------|--------|----------|----------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Result | Weighted F1 | 0.4713 | **0.5076** | **+3.6%** |
| Over 2.5 | AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

### Phase 1 → Phase 2 (Optuna + Stacking)

| Model | Metrik | Phase 1 (40 feat) | Phase 2 (56 feat) | Delta |
|-------|--------|--------------------|--------------------|-------|
| Result | Accuracy | 0.4693 | **0.4758** | **+0.65 pp** |
| Result | Log Loss | 1.0280 | **1.0266** | **-0.14%** |
| Result | Weighted F1 | 0.4730 | **0.4780** | **+0.50 pp** |
| Over 2.5 | Accuracy | 0.5367 | **0.5476** | **+1.09 pp** |
| Over 2.5 | AUC | 0.5551 | **0.5574** | **+0.23 pp** |
| Home Goals | MAE | 0.9682 | **0.9639** | **-0.44%** |
| Away Goals | MAE | 0.8467 | **0.8458** | **-0.11%** |

### Walk-Forward CV (15 fold, sezon bazlı)

| Model | Ortalama | ± Std |
|-------|----------|-------|
| Result Accuracy | 0.4758 | 0.038 |
| Result Log Loss | 1.0266 | 0.031 |
| Result F1 | 0.4780 | 0.036 |
| Over 2.5 Accuracy | 0.5476 | 0.021 |
| Over 2.5 AUC | 0.5574 | 0.028 |
| Home Goals MAE | 0.9639 | 0.044 |
| Away Goals MAE | 0.8458 | 0.040 |

### Feature Importance (Top 5 — Result Model)

| Sıra | Feature | Importance |
|------|---------|-----------|
| 1 | `elo_diff` | 4.6% |
| 2 | `pred_away_goals` | 2.8% |
| 3 | `pred_home_goals` | 2.6% |
| 4 | `elo_diff_abs` | 2.3% |
| 5 | `pois_home_p0` | 1.9% |

## ✅ Tamamlananlar (Phase 1)

| # | Görev | Durum |
|---|-------|-------|
| 1 | Walk-Forward Cross Validation (15 fold) | ✅ |
| 2 | Feature genişletme (7 → 40) | ✅ |
| 3 | Feature Importance analizi (4 model) | ✅ |
| 4 | Poisson features (loop içi, point-in-time) | ✅ |
| 5 | Head-to-Head features (cross-season) | ✅ |
| 6 | Momentum (last2/last3) + Consistency | ✅ |
| 7 | Dinamik K-factor ELO | ✅ |
| 8 | Baseline vs Improved karşılaştırma | ✅ |
| 9 | Pipeline automation (pipeline.py) | ✅ |
| 10 | Test suite (25 test) | ✅ |

### Phase 2 Tamamlananlar

| # | Görev | Durum |
|---|-------|-------|
| 11 | Home/Away venue-split stats (9 feature) | ✅ |
| 12 | Fixture congestion (3 feature) | ✅ |
| 13 | Optuna Bayesian tuning (260 trial) | ✅ |
| 14 | Stacking Ensemble (cascade: goals → result/over25) | ✅ |
| 15 | Draw bias optimization (0.03) | ✅ |

### Phase 3 Tamamlananlar

| # | Görev | Durum |
|---|-------|-------|
| 16 | Feature selection/pruning (52→25, 43→36, 46→23) | ✅ |
| 17 | Probability calibration (XGBoost zaten iyi kalibre) | ✅ |
| 18 | SHAP explanations (TreeSHAP, 4 model) | ✅ |
| 19 | LightGBM / CatBoost benchmark (XGBoost en iyi) | ✅ |

## 🔜 Gelecek İyileştirmeler (Phase 3 — Kalan)

| # | Görev | Beklenen Katkı | Zorluk |
|---|-------|---------------|--------|
| 1 | Injury/lineup data (agent layer) | +3-5% | 🔴 Zor |

## Veri Özeti

| Metrik | Değer |
|--------|-------|
| Toplam maç | 6,319 |
| Sezon | 20 (2005/06 – 2025/26) |
| Aktif takım | 18 |
| Class dağılımı | Home %45.7, Draw %25.7, Away %28.6 |

## Hızlı Komutlar

```bash
python pipeline.py                              # Full pipeline
python pipeline.py --from-step 5                # Model eğitiminden itibaren
python -m pytest tests/ -v                      # 25 test
uvicorn app.main:app --reload --port 8000       # API başlat
python analysis/walk_forward_cv.py              # Walk-Forward CV
python analysis/feature_importance.py           # Feature Importance
python analysis/compare_baseline_vs_improved.py # Karşılaştırma
python analysis/optuna_tuning.py                # Optuna Bayesian tuning (260 trial)
python TEST_2/train_ensemble.py                 # Stacking ensemble eğitimi
python analysis/feature_selection.py             # Feature selection/pruning
python analysis/calibration_analysis.py          # Probability calibration
python analysis/shap_analysis.py                 # SHAP explanations
python analysis/model_benchmark.py               # LightGBM/CatBoost benchmark
```

---

**Durum:** Phase 3 devam ediyor (4/6 tamamlandı) | **Son güncelleme:** Şubat 2026
