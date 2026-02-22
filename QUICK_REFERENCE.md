# Quick Reference - Model Durum ve Performans Özeti

> **Son Güncelleme:** Şubat 2026 — Tüm Phase 1 iyileştirmeleri tamamlandı.

## Güncel Model Durumu

| Model | Feature | Output | Durum |
|-------|---------|--------|-------|
| **Result** | 40 feature | P(Home/Draw/Away) | ✅ Aktif |
| **Home Goals** | 33 feature | Tahmini gol (Poisson) | ✅ Aktif |
| **Away Goals** | 33 feature | Tahmini gol (Poisson) | ✅ Aktif |
| **Over/Under** | 34 feature | P(Over/Under 2.5) | ✅ Aktif |

## 40 Feature Kategorileri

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

### Walk-Forward CV (15 fold, sezon bazlı)

| Model | Ortalama | ± Std |
|-------|----------|-------|
| Result Accuracy | 0.4585 | 0.032 |
| Result Log Loss | 1.0287 | 0.028 |
| Over 2.5 AUC | 0.5533 | 0.031 |
| Home Goals MAE | 0.9668 | 0.042 |
| Away Goals MAE | 0.8465 | 0.040 |

### Feature Importance (Top 5 — Result Model)

| Sıra | Feature | Importance |
|------|---------|-----------|
| 1 | `elo_diff` | 10.6% |
| 2 | `ppg_diff` | 5.4% |
| 3 | `elo_diff_abs` | 3.8% |
| 4 | `home_gd_per_game` | 2.8% |
| 5 | `home_form_last2` | 2.7% |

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

## 🔜 Gelecek İyileştirmeler

| # | Görev | Beklenen Katkı | Zorluk |
|---|-------|---------------|--------|
| 1 | Ensemble/Stacking (cascade: goals→result) | +2-4% | 🔴 Zor |
| 2 | Optuna hyperparameter tuning | +1-3% | 🟡 Orta |
| 3 | Home/Away split istatistikleri | +1-2% | 🟢 Kolay |
| 4 | Fixture congestion | +0.5-1% | 🟢 Kolay |
| 5 | SHAP explanations | interpretability | 🟡 Orta |
| 6 | Injury/lineup data (agent layer) | +3-5% | 🔴 Zor |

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
```

---

**Durum:** Phase 1 tamamlandı | **Son güncelleme:** Şubat 2026
