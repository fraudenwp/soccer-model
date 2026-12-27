# Improvements

February 2026. Phases 1 and 2 are done, phase 3 is partly done.

## Phase 1

| | File | |
|---|---|---|
| Walk-forward CV | `analysis/walk_forward_cv.py` | 15 folds, one per season. Result accuracy 0.4585 ± 0.032, log loss 1.0287 ± 0.028 |
| More features, 7 to 40 | `features/training_2.py` | Form over 2, 3 and 5 matches, consistency, draw rates, goals, Poisson, head-to-head over the last 10 meetings |
| Feature importance | `analysis/feature_importance.py` | For four models. On top: `elo_diff` (10.6%), `ppg_diff` (5.4%) |
| Better parameters | | Chosen by hand first, replaced by Optuna in phase 2 |
| Evaluation | `analysis/compare_baseline_vs_improved.py` | Accuracy, log loss, F1, AUC and MAE. Results in `analysis/results/` |
| Pipeline | `pipeline.py` | All steps with one command, `--from-step`, `--list` |
| Tests | `tests/` | 25 tests: 17 for ELO, 8 for the data |

### Results

| Model | Metric | Baseline (7 feat) | Improved (40 feat) | Delta |
|-------|--------|--------------------|---------------------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Over 2.5 | AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

## Phase 2

**Venue split** (`features/training_2.py`, `app/utils/features.py`). Nine features for how
a team does only at home or only away:

```python
home_home_ppg, home_home_gd_per_game, home_home_goals_per_game, home_home_conceded_per_game
away_away_ppg, away_away_gd_per_game, away_away_goals_per_game, away_away_conceded_per_game
venue_ppg_diff  # home_home_ppg - away_away_ppg
```

**Days of rest** (same files). Three features: `home_days_rest`, `away_days_rest`, `rest_diff`.

**Optuna tuning** (`analysis/optuna_tuning.py`). 260 trials (80 for the result, 60 for each
of the others) with walk-forward CV as the objective. The parameters are in
`models2/best_hyperparameters.json`. What came out of it:

- Stronger regularisation was needed (`reg_lambda` from 1.0 to 2.97–4.87).
- A smaller `subsample` (about 0.60–0.78) reduces overfitting.
- The over 2.5 model gained the most (+1.09 pp accuracy).

**Stacking** (`training/train_ensemble.py`). The goal models run first and feed the other two:

```
Goal models (base) → pred_home_goals, pred_away_goals, pred_total_goals
                           ↓ meta-features
Result model   = 52 base + 3 meta = 55 features
Over 2.5 model = 46 base + 3 meta = 49 features
```

The meta-features come from out-of-fold predictions, and the draw bias is set to 0.03.

### Walk-forward CV, phase 1 and phase 2

| Model | Metric | Phase 1 | Phase 2 | Delta |
|-------|--------|---------|---------|-------|
| Result | Accuracy | 0.4693 | **0.4758** | **+0.65 pp** |
| Result | Log Loss | 1.0280 | **1.0266** | **-0.14%** |
| Result | F1 | 0.4730 | **0.4780** | **+0.50 pp** |
| Over 2.5 | Accuracy | 0.5367 | **0.5476** | **+1.09 pp** |
| Over 2.5 | AUC | 0.5551 | **0.5574** | **+0.23 pp** |
| Home Goals | MAE | 0.9682 | **0.9639** | **-0.44%** |
| Away Goals | MAE | 0.8467 | **0.8458** | **-0.11%** |

## Phase 3

**Feature pruning** (`analysis/feature_selection.py`). Permutation importance over
walk-forward CV. Result 52 to 25 features, goals 43 to 36, over 2.5 46 to 23. The
list is in `models2/pruned_features.json`.

**Calibration** (`analysis/calibration_analysis.py`). Platt scaling and isotonic regression
were compared with the plain output. The plain output was the best. Report:
`analysis/results/calibration_report.json`.

**SHAP** (`analysis/shap_analysis.py`). Summary, per-class and interaction plots for four
models, in `analysis/results/`.

**LightGBM and CatBoost** (`analysis/model_benchmark.py`). XGBoost is the best at
classification, CatBoost is slightly better at goals. Report:
`analysis/results/model_benchmark.json`.

### Walk-forward CV, phase 2 and phase 3 (pruned features)

| Model | Metric | Phase 2 | Phase 3 | Delta |
|-------|--------|---------|---------|-------|
| Result | Accuracy | 0.4758 | 0.4698 | -0.60 pp |
| Result | Log Loss | 1.0266 | 1.0284 | +0.18% |
| Over 2.5 | Accuracy | 0.5476 | 0.5479 | +0.03 pp |
| Over 2.5 | AUC | 0.5574 | 0.5586 | +0.12 pp |
| Home Goals | MAE | 0.9639 | 0.9646 | ≈0 |
| Away Goals | MAE | 0.8458 | 0.8455 | -0.03% |

### Open

| | Expected gain | Effort |
|---|---|---|
| Injuries and line-ups | +3-5% | 20h |
| Faster API | latency | 4h |
