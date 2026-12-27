# Analysis summary

February 2026. Süper Lig match prediction, stacking ensemble with pruned features.
Phase 3 is partly done (4 of 6 items).

## Results

### Holdout test set (80/20, split by date)

| Model | Metric | Baseline (7 feat) | Improved (40 feat) | Delta |
|-------|--------|--------------------|---------------------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Result | Weighted F1 | 0.4713 | **0.5076** | **+3.6%** |
| Over 2.5 | Accuracy | 0.5364 | **0.5562** | **+2.0%** |
| Over 2.5 | ROC AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

### Walk-forward cross-validation (15 folds, Optuna parameters)

| Model | Mean | ± Std |
|-------|----------|-------|
| Result Accuracy | 0.4758 | 0.038 |
| Result Log Loss | 1.0266 | 0.031 |
| Result F1 | 0.4780 | 0.036 |
| Over 2.5 Accuracy | 0.5476 | 0.021 |
| Over 2.5 AUC | 0.5574 | 0.028 |
| Home Goals MAE | 0.9639 | 0.044 |
| Away Goals MAE | 0.8458 | 0.040 |

### Ensemble on the holdout set

| Model | Metric | Value |
|-------|--------|-------|
| Result | Accuracy (stacked, draw_bias=0.03) | 0.50 |
| Result | Log Loss | 1.0027 |
| Over 2.5 | Accuracy | 0.5523 |
| Over 2.5 | AUC | 0.5781 |

## What is there

- 56 features: ELO, form over several windows, head-to-head, Poisson, goals, consistency, venue split, days of rest, plus meta-features
- ELO with a K factor that depends on the goal difference
- Walk-forward CV, one fold per season (15 folds)
- Feature importance for four models
- Comparison of the baseline and the improved version, saved as JSON
- A pipeline script (`pipeline.py`)
- Data validation: missing values, ranges, duplicates
- 25 tests
- FastAPI and Docker
- Features computed only from matches played before the one being predicted, so no leakage
- Train and test split by date
- Stacking: goals first, then result and over 2.5
- Optuna tuning with 260 trials
- Draw bias optimisation
- Feature pruning (result 52 to 25, goals 43 to 36, over 2.5 46 to 23)
- Calibration check: XGBoost was already well calibrated
- SHAP for all four models
- LightGBM and CatBoost comparison: XGBoost is better at classification, CatBoost at goals

Not there yet: injuries and line-ups.

## Data

| | |
|---|---|
| Matches | 6,319 |
| Seasons | 20 (2005/06 – 2025/26) |
| Dates | 2006-08-04 to 2026-02-02 |
| Features used | Result: 28 (25 + 3 meta), goals: 36, over 2.5: 26 (23 + 3 meta) |
| Teams | 18 current, 49 in total |
| Home wins | 2,888 (45.7%) |
| Draws | 1,624 (25.7%) |
| Away wins | 1,807 (28.6%) |

## Most important features

### Result model, after stacking

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | elo_diff | 4.6% |
| 2 | pred_away_goals | 2.8% |
| 3 | pred_home_goals | 2.6% |
| 4 | elo_diff_abs | 2.3% |
| 5 | pois_home_p0 | 1.9% |

### Over 2.5 model

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | pred_total_goals | 3.0% |
| 2 | elo_diff_abs | 2.6% |
| 3 | away_avg_goals_last5 | 2.5% |
| 4 | away_gd_per_game | 2.4% |
| 5 | rest_diff | 2.4% |

- `elo_diff` is still the strongest feature, but after stacking the importance is spread more evenly.
- The predicted goals made it into the top five, so the cascade is doing something useful.
- `rest_diff` is in the top five for over 2.5. Days of rest were a worthwhile addition.
- `away_avg_goals_last5` and `away_gd_per_game` also matter for over 2.5.

## Architecture

```
Pipeline (python pipeline.py):
  seasons_merge → elo_update → latest_elo → training_2 → merge_datasets → validation → [tune] → ensemble

API (uvicorn app.main:app):
  Start: load the models and the data
  ├── GET  /health
  ├── GET  /teams
  └── POST /predict → base features → goals → + 3 meta-features → result and over 2.5
```

## Phase 3

| | Task | Expected gain | Effort | |
|---|---|---|---|---|
| 1 | Feature pruning | | 6h | done |
| 2 | Probability calibration | | 4h | done |
| 3 | SHAP | | 4h | done |
| 4 | LightGBM and CatBoost comparison | | 6h | done |
| 5 | Injury data | +3-5% | 20h | open |
| 6 | API caching and batching | latency | 4h | open |

## Risks

| Risk | Likelihood | Impact | What helps |
|---|---|---|---|
| New features do not help | low | medium | Ablation test with walk-forward CV |
| Overfitting from too many features | low | high | Watch the CV standard deviation, regularisation |
| Data leakage | very low | critical | Features computed point in time |
| Slower inference | low | low | Under 100 ms now, caching can be added |
