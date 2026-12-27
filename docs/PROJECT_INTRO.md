# Technical details

How the data is prepared, what the features are and how the models are trained.
For setup and the API see the [README](../README.md).

This describes the Süper Lig version in `models2/`, as of February 2026.

## Data pipeline

```
SportMonks API
  ↓
data/sportmonks/fixtures_raw/        # raw fixtures, one JSON per season
  ↓
features/seasons_merge.py            # all seasons → seasonal_processed/
  ↓
features/elo_update.py               # ELO → elo_updated.parquet
  ↓
features/latest_elo.py               # ELO of the current season → current_elo.parquet
  ↓
features/training_2.py               # rolling features → final_training_dataset_2.parquet
  ↓
features/merge_datasets.py           # both versions → final_training_dataset.parquet
  ↓
features/data_validation.py          # missing values, ranges, duplicates
  ↓
training/train_ensemble.py           # training → models2/*.pkl
```

```bash
python pipeline.py                   # prepare the data
python pipeline.py --from-step elo   # from one step onwards
python pipeline.py --list            # list the steps
python pipeline.py --train           # tuning, pruning and training
```

## ELO

| | Value | |
|---|---|---|
| Start | 1500 | Every team |
| New team | 1400 | First time in the league |
| K, 1 goal difference | 20 | |
| K, 2 goals | 30 | |
| K, 3 or more | 35+ | |
| Home advantage | +200 | Added to the ELO difference |
| New season | 25% | Pulled back towards 1500 |

```python
def dynamic_k(goal_diff, base_k=20):
    if goal_diff <= 1: return base_k
    elif goal_diff == 2: return base_k * 1.5
    else: return base_k * (1.75 + (goal_diff - 3) * 0.1)

# at the start of a season
new_elo = 0.75 * old_elo + 0.25 * 1500
```

## Features

56 per match, plus 3 meta-features from stacking. All of them use only matches
played before the one being predicted.

| Group | | |
|---|---|---|
| ELO | 2 | `elo_diff`, `elo_diff_abs` |
| Points and goal difference | 5 | `ppg_diff`, `home/away_ppg`, `home/away_gd_per_game` |
| Form | 6 | Points in the last 2, 3 and 5 matches: `home/away_form_last5`, `_last3`, `_last2` |
| Consistency | 2 | Standard deviation of the last 5 results: `home/away_consistency` |
| Draw rates | 3 | `home/away_draw_rate`, `combined_draw_rate` |
| Goals | 8 | `home/away_goals_per_game`, `home/away_conceded_per_game`, `home/away_avg_goals_last5`, `home/away_avg_conceded_last5` |
| Poisson | 6 | `pois_home_p0`, `pois_home_p1`, `pois_away_p0`, `pois_away_p1`, `pois_draw_prob`, `expected_total_goals` |
| Head-to-head | 8 | Last 10 meetings: `h2h_matches`, wins and draws, `h2h_home_win_rate`, `h2h_draw_rate`, average goals |
| Venue split | 9 | Home team at home, away team away, `venue_ppg_diff` |
| Days of rest | 3 | `home_days_rest`, `away_days_rest`, `rest_diff` |
| Meta-features | 3 | `pred_home_goals`, `pred_away_goals`, `pred_total_goals` |

The Poisson features come from the goal average of the last 5 matches:

```python
pois_home_p0 = poisson.pmf(0, home_avg_goals_last5)  # home team scores 0
pois_home_p1 = poisson.pmf(1, home_avg_goals_last5)  # home team scores 1
pois_draw_prob = Σ P(home=k) × P(away=k) for k=0..3
expected_total_goals = home_avg + away_avg
```

## Training

**Result**, `XGBClassifier`, stacked. Classes: 0 away win, 1 draw, 2 home win.

```
objective: multi:softprob  |  num_class: 3
features: 28 (25 base + 3 meta)
n_estimators=800, max_depth=5, lr=0.021
subsample: 0.60  |  colsample_bytree: 0.72
reg_alpha: 0.018  |  reg_lambda: 2.97
early_stopping_rounds: 100  |  draw_bias: 0.03
class weights: compute_sample_weight("balanced")
```

**Goals**, `XGBRegressor`, base layer.

```
objective: count:poisson  |  features: 36
home: n_estimators=1800, max_depth=3, lr=0.075, reg_lambda=0.58
away: n_estimators=2400, max_depth=3, lr=0.007, reg_lambda=3.64
early_stopping_rounds: 80
```

**Over 2.5**, `XGBClassifier`, stacked.

```
objective: binary:logistic  |  features: 26 (23 base + 3 meta)
n_estimators=2100, max_depth=3, lr=0.031
min_child_weight: 12  |  reg_lambda: 4.87
scale_pos_weight: 1.04  |  early_stopping_rounds: 80
```

The parameters were found with Optuna in 260 trials.

## Results

### Baseline (7 features) and improved version (40 features)

| Model | Metric | Baseline | Improved | Delta |
|-------|--------|----------|----------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Result | Weighted F1 | 0.4713 | **0.5076** | **+3.6%** |
| Over 2.5 | Accuracy | 0.5364 | **0.5562** | **+2.0%** |
| Over 2.5 | ROC AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

### Walk-forward cross-validation (15 folds, one per season)

| Model | Mean | Std Dev |
|-------|----------|---------|
| Result Accuracy | 0.4758 | ± 0.038 |
| Result Log Loss | 1.0266 | ± 0.031 |
| Result F1 | 0.4780 | ± 0.036 |
| Over 2.5 Accuracy | 0.5476 | ± 0.021 |
| Over 2.5 AUC | 0.5574 | ± 0.028 |
| Home Goals MAE | 0.9639 | ± 0.044 |
| Away Goals MAE | 0.8458 | ± 0.040 |

### Most important features

| Result (Stacked) | Home Goals | Away Goals | Over 2.5 (Stacked) |
|--------|------------|------------|----------|
| elo_diff (4.6%) | elo_diff (11.7%) | elo_diff (6.4%) | pred_total_goals (3.0%) |
| pred_away_goals (2.8%) | ppg_diff (6.7%) | ppg_diff (4.2%) | elo_diff_abs (2.6%) |
| pred_home_goals (2.6%) | elo_diff_abs (3.8%) | home_avg_conceded (3.6%) | away_avg_goals_last5 (2.5%) |
| elo_diff_abs (2.3%) | home_goals_pg (3.4%) | home_form_last2 (3.5%) | rest_diff (2.4%) |
| pois_home_p0 (1.9%) | away_ppg (3.1%) | away_goals_pg (3.4%) | pois_home_p1 (2.3%) |

## Tests

```bash
python -m pytest tests/ -v
```

| File | Tests | |
|---|---|---|
| `test_elo.py` | 17 | expected_score, actual_score, dynamic_k, season_revert |
| `test_data_validation.py` | 8 | missing values, target classes, duplicates, ELO range, goals |

## Data

- `final_training_dataset.parquet`: 6,319 rows and 59 columns, 20 seasons from 2005/06
  to 2025/26, matches from 2006-08-04 to 2026-02-02. Home wins 45.7%, draws 25.7%, away
  wins 28.6%.
- `current_elo.parquet`: `team_id`, `current_elo` and `last_fixture_id` of the 18 current teams.
- `seasonal_processed/`: 21 season files with match statistics.

## A prediction, step by step

```
POST /predict
  ↓
assemble the features
  ├── ELO                # current_elo.parquet
  ├── rolling stats      # matches of the season
  ├── Poisson            # scipy.stats.poisson
  ├── head-to-head
  ├── venue split
  └── days of rest
  ↓
goal models              # home and away goals → 3 meta-features
  ↓
result and over 2.5 models
  ↓
JSON response
```

Models and data are loaded into memory on start, so a prediction reads nothing from disk.
