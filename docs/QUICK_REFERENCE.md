# Quick reference

February 2026, Süper Lig version (`models2/`).

| Model | Features | Output | Layer |
|---|---|---|---|
| Home goals | 36 | Expected goals (Poisson) | Base |
| Away goals | 36 | Expected goals (Poisson) | Base |
| Result | 28 (25 + 3 meta) | P(home / draw / away) | Stacked |
| Over 2.5 | 26 (23 + 3 meta) | P(over / under 2.5) | Stacked |

The features are listed in [PROJECT_INTRO.md](PROJECT_INTRO.md#features).

## Results

### Baseline (7 features) and improved version (40 features)

| Model | Metric | Baseline | Improved | Delta |
|-------|--------|----------|----------|-------|
| Result | Accuracy | 0.4707 | **0.5032** | **+3.2%** |
| Result | Log Loss | 1.0575 | **1.0038** | **-5.1%** |
| Result | Weighted F1 | 0.4713 | **0.5076** | **+3.6%** |
| Over 2.5 | AUC | 0.5731 | **0.5784** | **+0.5%** |
| Home Goals | MAE | 0.9866 | **0.9780** | **-0.9%** |
| Away Goals | MAE | 0.8731 | 0.8735 | ≈0 |

### Walk-forward CV, phase 1 and phase 2 (Optuna and stacking)

| Model | Metric | Phase 1 (40 feat) | Phase 2 (56 feat) | Delta |
|-------|--------|--------------------|--------------------|-------|
| Result | Accuracy | 0.4693 | **0.4758** | **+0.65 pp** |
| Result | Log Loss | 1.0280 | **1.0266** | **-0.14%** |
| Result | Weighted F1 | 0.4730 | **0.4780** | **+0.50 pp** |
| Over 2.5 | Accuracy | 0.5367 | **0.5476** | **+1.09 pp** |
| Over 2.5 | AUC | 0.5551 | **0.5574** | **+0.23 pp** |
| Home Goals | MAE | 0.9682 | **0.9639** | **-0.44%** |
| Away Goals | MAE | 0.8467 | **0.8458** | **-0.11%** |

### Walk-forward CV (15 folds, one per season)

| Model | Mean | ± Std |
|-------|----------|-------|
| Result Accuracy | 0.4758 | 0.038 |
| Result Log Loss | 1.0266 | 0.031 |
| Result F1 | 0.4780 | 0.036 |
| Over 2.5 Accuracy | 0.5476 | 0.021 |
| Over 2.5 AUC | 0.5574 | 0.028 |
| Home Goals MAE | 0.9639 | 0.044 |
| Away Goals MAE | 0.8458 | 0.040 |

### Most important features of the result model

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | `elo_diff` | 4.6% |
| 2 | `pred_away_goals` | 2.8% |
| 3 | `pred_home_goals` | 2.6% |
| 4 | `elo_diff_abs` | 2.3% |
| 5 | `pois_home_p0` | 1.9% |

## Data

6,319 matches from 20 seasons (2005/06 – 2025/26), 18 current teams. Home wins 45.7%,
draws 25.7%, away wins 28.6%.

## Commands

```bash
python pipeline.py                               # prepare the data
python pipeline.py --train                       # tuning, pruning and training
python -m pytest tests/ -v                       # tests
uvicorn app.main:app --reload --port 8000        # API
python analysis/walk_forward_cv.py               # walk-forward CV
python analysis/feature_importance.py            # feature importance
python analysis/compare_baseline_vs_improved.py  # comparison with the baseline
python analysis/optuna_tuning.py                 # tuning, 260 trials
python training/train_ensemble.py                # training
python analysis/feature_selection.py             # feature pruning
python analysis/calibration_analysis.py          # calibration
python analysis/shap_analysis.py                 # SHAP
python analysis/model_benchmark.py               # LightGBM and CatBoost
```
