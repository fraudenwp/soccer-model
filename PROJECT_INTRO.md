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
TEST_2/train_*.py                    # Model eğitimi → models2/*.pkl
```

Pipeline tek komutla çalıştırılabilir:
```bash
python pipeline.py                   # Tüm adımlar
python pipeline.py --from-step 3     # Belirli adımdan başla
python pipeline.py --list            # Adımları listele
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

## 🔧 Feature Engineering (40 Feature)

Her maç için 40 feature hesaplanır. Tüm features **point-in-time** hesaplanır (data leakage yok).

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

---

## 🎯 Model Eğitim Detayları

### Result Model (XGBClassifier)
```
objective: multi:softprob  |  num_class: 3
n_estimators: 2000  |  max_depth: 4  |  learning_rate: 0.02
gamma: 0.3  |  min_child_weight: 5
subsample: 0.75  |  colsample_bytree: 0.7
reg_alpha: 0.05  |  reg_lambda: 2.0
early_stopping_rounds: 100
Class weighting: compute_sample_weight("balanced")
```
**Sınıflar:** 0 = Deplasman, 1 = Beraberlik, 2 = Ev Sahibi

### Goals Models (XGBRegressor)
```
objective: count:poisson  |  n_estimators: 1500
max_depth: 4  |  learning_rate: 0.02
subsample: 0.8  |  colsample_bytree: 0.8
min_child_weight: 5  |  reg_lambda: 1.0
early_stopping_rounds: 80
Features: 33 (draw-related features hariç)
```

### Over 2.5 Model (XGBClassifier)
```
objective: binary:logistic  |  n_estimators: 1500
max_depth: 4  |  learning_rate: 0.02
scale_pos_weight: auto (class ratio)
early_stopping_rounds: 80
Features: 34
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
| Result Accuracy | 0.4585 | ± 0.032 |
| Result Log Loss | 1.0287 | ± 0.028 |
| Over 2.5 Accuracy | 0.5378 | ± 0.027 |
| Over 2.5 AUC | 0.5533 | ± 0.031 |
| Home Goals MAE | 0.9668 | ± 0.042 |
| Away Goals MAE | 0.8465 | ± 0.040 |

### Feature Importance (Top 5)

| Result | Home Goals | Away Goals | Over 2.5 |
|--------|------------|------------|----------|
| elo_diff (10.6%) | elo_diff (11.7%) | elo_diff (6.4%) | elo_diff_abs (4.0%) |
| ppg_diff (5.4%) | ppg_diff (6.7%) | ppg_diff (4.2%) | elo_diff (3.9%) |
| elo_diff_abs (3.8%) | elo_diff_abs (3.8%) | home_avg_conceded (3.6%) | h2h_away_wins (3.2%) |
| home_gd (2.8%) | home_goals_pg (3.4%) | home_form_last2 (3.5%) | pois_home_p1 (3.2%) |
| home_form_last2 (2.7%) | away_ppg (3.1%) | away_goals_pg (3.4%) | away_form_last3 (3.2%) |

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
      assemble_features()          # 40 feature hesapla
        ├── ELO lookup              # current_elo.parquet
        ├── Rolling stats lookup    # season match data → build_rolling_stats()
        ├── Poisson computation     # scipy.stats.poisson
        └── H2H lookup              # build_h2h_history()
        ↓
      4x model.predict()           # result + goals + over25
        ↓
      PredictResponse JSON
```

Startup'ta tüm veriler belleğe yüklenir, inference sırasında disk I/O yapılmaz.

---

**Son Güncelleme**: Şubat 2026
