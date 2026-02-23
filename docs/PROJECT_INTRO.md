# ⚽ Soccer Model - Teknik Detaylar

Bu belge projenin iç yapısını, veri pipeline'ını, feature engineering mantığını ve model eğitim yaklaşımını açıklar.

> API kullanım kılavuzu için: [README.md](README.md)

---

## 📊 Veri Pipeline'ı

Veri, SportMonks API'den çekilip aşağıdaki sırayla işlenir:

```
SportMonks API
  ↓
data/sportmonks/fixtures_raw/        # Ham fixture JSON'ları (sezon bazlı)
  ↓
features/seasons_merge.py            # Tüm sezonları birleştir → seasonal_processed/
  ↓
features/elo_update.py               # Dinamik ELO hesapla → elo_updated.parquet
  ↓
features/latest_elo.py               # Güncel sezon ELO'su → current_elo.parquet
  ↓
features/training_2.py               # Rolling features üret → final_training_dataset_2.parquet
  ↓
features/merge_datasets.py           # V1+V2 birleştir → final_training_dataset.parquet
  ↓
features/data_validation.py          # Kalite kontrol (null, range, duplicate)
  ↓
TEST_2/train_ensemble.py             # Stacking ensemble eğitimi → models2/*.pkl
```

Pipeline tek komutla çalıştırılabilir:
```bash
python pipeline.py                   # Tüm adımlar
python pipeline.py --from-step 3     # Belirli adımdan başla
python pipeline.py --list            # Adımları listele
python pipeline.py --train           # Sadece model eğitimi (tune + ensemble)
```

---

## 🧠 ELO Sistemi

Modifiye Elo rating sistemi kullanılmaktadır:

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| Başlangıç | 1500 | Tüm takımların base ELO'su |
| Yeni takım | 1400 | Lige ilk kez çıkan takım |
| K-factor (1 gol fark) | 20 | Standart güncelleme |
| K-factor (2 gol fark) | 30 | Daha agresif güncelleme |
| K-factor (3+ gol fark) | 35+ | En agresif güncelleme |
| Home advantage | +200 | ELO farkına eklenen ev avantajı |
| Sezon mean reversion | %25 | Her sezon başında ELO'lar 1500'e %25 çekilir |

```python
# Dinamik K-factor formülü
def dynamic_k(goal_diff, base_k=20):
    if goal_diff <= 1: return base_k
    elif goal_diff == 2: return base_k * 1.5
    else: return base_k * (1.75 + (goal_diff - 3) * 0.1)

# Sezon başı reversion
new_elo = 0.75 * old_elo + 0.25 * 1500
```

---

## 🔧 Feature Engineering (56 Feature)

Her maç için 56 feature hesaplanır (+ 3 meta-feature stacking ile). Tüm features **point-in-time** hesaplanır (data leakage yok).

### 1. ELO Features (2)
- `elo_diff`: home_elo - away_elo
- `elo_diff_abs`: |elo_diff|

### 2. Performans Features (5)
- `ppg_diff`: home_ppg - away_ppg
- `home_ppg` / `away_ppg`: Sezon puan ortalaması
- `home_gd_per_game` / `away_gd_per_game`: Gol farkı ortalaması

### 3. Form Features — Çoklu Pencere (6)
Son 2, 3 ve 5 maçtaki puan toplamları:
- `home_form_last5`, `home_form_last3`, `home_form_last2`
- `away_form_last5`, `away_form_last3`, `away_form_last2`

### 4. Tutarlılık (2)
- `home_consistency` / `away_consistency`: Son 5 maç sonuçlarının std dev'i

### 5. Beraberlik Oranları (3)
- `home_draw_rate` / `away_draw_rate`: Takımın beraberlik oranı
- `combined_draw_rate`: İki takımın ortalama beraberlik oranı

### 6. Gol İstatistikleri (8)
- `home/away_goals_per_game`: Maç başına attığı gol
- `home/away_conceded_per_game`: Maç başına yediği gol
- `home/away_avg_goals_last5`: Son 5 maç ortalama atılan gol
- `home/away_avg_conceded_last5`: Son 5 maç ortalama yenilen gol

### 7. Poisson Features (6)
Scipy Poisson dağılımından hesaplanan olasılıklar:
```python
pois_home_p0 = poisson.pmf(0, home_avg_goals_last5)  # Ev 0 gol atma ihtimali
pois_home_p1 = poisson.pmf(1, home_avg_goals_last5)  # Ev 1 gol atma ihtimali
pois_draw_prob = Σ P(home=k) × P(away=k) for k=0..3  # Beraberlik ihtimali
expected_total_goals = home_avg + away_avg
```
**Not:** Poisson features her maç için **loop içinde** hesaplanır (point-in-time).

### 8. Head-to-Head Features (8)
Son 10 karşılaşmadan türetilir (cross-season):
- `h2h_matches`, `h2h_home_wins`, `h2h_away_wins`, `h2h_draws`
- `h2h_home_win_rate`, `h2h_draw_rate`
- `h2h_home_goals_avg`, `h2h_away_goals_avg`

### 9. Venue-Split İstatistikleri — Phase 2 (9)
Takımların sadece ev veya deplasman maçlarındaki performansı:
- `home_home_ppg` / `away_away_ppg`: Venue-specific PPG
- `home_home_gd_per_game` / `away_away_gd_per_game`: Venue-specific gol farkı
- `home_home_goals_per_game` / `away_away_goals_per_game`: Venue-specific atılan gol
- `home_home_conceded_per_game` / `away_away_conceded_per_game`: Venue-specific yenilen gol
- `venue_ppg_diff`: home_home_ppg - away_away_ppg

### 10. Fixture Congestion — Phase 2 (3)
- `home_days_rest` / `away_days_rest`: Son maçtan bu yana geçen gün
- `rest_diff`: home_days_rest - away_days_rest

### 11. Stacking Meta-Features — Phase 2 (3)
Gol modellerinin tahminleri, result ve over25 modellerine cascade olarak beslenir:
- `pred_home_goals`: Home goals modelinin tahmini
- `pred_away_goals`: Away goals modelinin tahmini
- `pred_total_goals`: pred_home + pred_away

---

## 🎯 Model Eğitim Detayları

### Result Model (XGBClassifier — Stacked)
```
objective: multi:softprob  |  num_class: 3
Features: 28 (25 base + 3 meta-features)
Optuna-tuned: n_estimators=800, max_depth=5, lr=0.021
subsample: 0.60  |  colsample_bytree: 0.72
reg_alpha: 0.018  |  reg_lambda: 2.97
early_stopping_rounds: 100  |  draw_bias: 0.03
Class weighting: compute_sample_weight("balanced")
```
**Sınıflar:** 0 = Deplasman, 1 = Beraberlik, 2 = Ev Sahibi

### Goals Models (XGBRegressor — Base Layer)
```
objective: count:poisson  |  Features: 36
Home: n_estimators=1800, max_depth=3, lr=0.075, reg_lambda=0.58
Away: n_estimators=2400, max_depth=3, lr=0.007, reg_lambda=3.64
Parametreler Optuna Bayesian tuning ile optimize edildi (260 trial)
early_stopping_rounds: 80
```

### Over 2.5 Model (XGBClassifier — Stacked)
```
objective: binary:logistic  |  Features: 26 (23 base + 3 meta)
Optuna-tuned: n_estimators=2100, max_depth=3, lr=0.031
min_child_weight: 12  |  reg_lambda: 4.87
scale_pos_weight: 1.04  |  early_stopping_rounds: 80
```

---

## 📈 Model Performansı

### Baseline (7 feat) → Improved (40 feat) Karşılaştırması

| Model | Metrik | Baseline | Improved | Delta |
|-------|--------|----------|----------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Result | Weighted F1 | 0.4713 | **0.5076** | **+3.6%** |
| Over 2.5 | Accuracy | 0.5364 | **0.5562** | **+2.0%** |
| Over 2.5 | ROC AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

### Walk-Forward Cross Validation (15 fold, sezon bazlı)

| Model | Ortalama | Std Dev |
|-------|----------|---------|
| Result Accuracy | 0.4758 | ± 0.038 |
| Result Log Loss | 1.0266 | ± 0.031 |
| Result F1 | 0.4780 | ± 0.036 |
| Over 2.5 Accuracy | 0.5476 | ± 0.021 |
| Over 2.5 AUC | 0.5574 | ± 0.028 |
| Home Goals MAE | 0.9639 | ± 0.044 |
| Away Goals MAE | 0.8458 | ± 0.040 |

### Feature Importance (Top 5)

| Result (Stacked) | Home Goals | Away Goals | Over 2.5 (Stacked) |
|--------|------------|------------|----------|
| elo_diff (4.6%) | elo_diff (11.7%) | elo_diff (6.4%) | pred_total_goals (3.0%) |
| pred_away_goals (2.8%) | ppg_diff (6.7%) | ppg_diff (4.2%) | elo_diff_abs (2.6%) |
| pred_home_goals (2.6%) | elo_diff_abs (3.8%) | home_avg_conceded (3.6%) | away_avg_goals_last5 (2.5%) |
| elo_diff_abs (2.3%) | home_goals_pg (3.4%) | home_form_last2 (3.5%) | rest_diff (2.4%) |
| pois_home_p0 (1.9%) | away_ppg (3.1%) | away_goals_pg (3.4%) | pois_home_p1 (2.3%) |

---

## 🧪 Test Altyapısı

```bash
python -m pytest tests/ -v    # 25 test
```

| Test dosyası | Testler | Kapsam |
|-------------|---------|--------|
| `test_elo.py` | 17 | expected_score, actual_score, dynamic_k, season_revert |
| `test_data_validation.py` | 8 | nulls, target classes, duplicates, ELO range, goals |

---

## 📊 Veri Yapısı

### Eğitim Dataset'i (`final_training_dataset.parquet`)
- **6,319 satır** × 59 sütun
- 20 sezon: 2005/06 – 2025/26
- Class dağılımı: Away=1807 (%28.6), Draw=1624 (%25.7), Home=2888 (%45.7)
- Tarih aralığı: 2006-08-04 → 2026-02-02

### Güncel ELO (`current_elo.parquet`)
18 aktif takım, `team_id` + `current_elo` + `last_fixture_id`

### Sezon Verileri (`seasonal_processed/`)
21 sezon parquet dosyası, her biri maç bazlı detaylı istatistik

---

## 🏗️ API Mimarisi

```
uvicorn (ASGI)
  ↓
FastAPI app (app/main.py)
  ├── Lifespan: startup'ta 4 model + veri yüklenir
  ├── GET /health → state check
  ├── GET /teams → team_registry
  └── POST /predict
        ↓
      assemble_features()          # 25 base feature hesapla
        ├── ELO lookup              # current_elo.parquet
        ├── Rolling stats lookup    # season match data → build_rolling_stats()
        ├── Poisson computation     # scipy.stats.poisson
        ├── H2H lookup              # build_h2h_history()
        ├── Venue-split stats       # home/away specific
        └── Fixture congestion      # days since last match
        ↓
      Cascade Inference:
        goals_predict()            # home/away goals → 3 meta-features
        ↓
      result/over25_predict()      # 25 base + 3 meta → stacked prediction
        ↓
      PredictResponse JSON
```

Startup'ta 5 model + tüm veriler belleğe yüklenir, inference sırasında disk I/O yapılmaz.

---

**Son Güncelleme**: Şubat 2026
