# Quick Reference - 1-Page Model Improvement Summary

## Current State

| Model | Input | Output | Status |
|-------|-------|--------|--------|
| **Result** | 7 features | P(Home/Draw/Away) | ✓ Active |
| **Home Goals** | 7 features | Predicted goals (0-5) | ✓ Active |
| **Away Goals** | 7 features | Predicted goals (0-5) | ✓ Active |
| **Over/Under** | 7 features | P(Over/Under 2.5) | ✓ Active |

## 7 Current Features

1. `elo_diff` - Team strength difference (most important)
2. `home_ppg` - Home team points per game
3. `away_ppg` - Away team points per game
4. `home_gd_per_game` - Home goal difference per match
5. `away_gd_per_game` - Away goal difference per match
6. `home_form_last5` - Last 5 matches points (0-15 scale)
7. `away_form_last5` - Last 5 matches points (0-15 scale)

## Top 5 Improvement Opportunities

### 1. Cross-Validation (4 hours, HIGH impact)
```
Current:  1x 80/20 split → Single performance estimate
Target:   5-fold time-series CV → Robust metrics ± confidence intervals
Expected: +3-5% reliability improvement
Files:    analysis/cross_validation.py
```

### 2. Feature Expansion (10 hours, HIGH impact)
```
Current:  7 features
Target:   20-25 features (add momentum, H2H, Poisson, consistency)
Expected: +5-10% accuracy improvement
Files:    features/extended_features.py
```

### 3. Hyperparameter Tuning (6 hours, MEDIUM impact)
```
Current:  Conservative defaults (max_depth=3-4, lr=0.01-0.03, subsample=0.7)
Target:   Grid search optimal params
Expected: +2-4% accuracy improvement
Files:    models/hyperparameter_tuning.py
```

### 4. Ensemble Integration (8 hours, MEDIUM-HIGH impact)
```
Current:  4 independent models
Target:   Cascade: goals → meta-learner for result/over
Expected: +3-5% accuracy improvement
Files:    models/ensemble_model.py
```

### 5. Feature Importance & Ablation (3 hours, MEDIUM impact)
```
Current:  Unknown which features matter
Target:   Visualize importance, test ablations
Expected: Better feature engineering decisions
Files:    analysis/feature_importance.py
```

## Implementation Timeline

| Phase | Duration | Tasks | Effort | Expected Gain |
|-------|----------|-------|--------|---|
| **Phase 1** | 2 weeks | CV setup, feature expansion, tuning, evaluation | 20h | +8-15% |
| **Phase 2** | 2 weeks | Extended features, hyperopt, stacking | 25h | +8-15% (cumulative) |
| **Phase 3** | 2 weeks | LightGBM, production optimization | 20h | +5-10% (cumulative) |

**Total potential:** 15-30% accuracy improvement in 4-6 weeks

## File Structure to Create

```
soccer-model/
├── analysis/
│   ├── feature_importance.py       (3h, extract & visualize)
│   ├── cross_validation.py         (4h, time-series CV)
│   └── comprehensive_evaluation.py (4h, all metrics + report)
├── features/
│   └── extended_features.py        (6h, 20+ features)
├── models/
│   ├── hyperparameter_tuning.py    (6h, grid search)
│   └── ensemble_model.py           (8h, stacking)
└── notebooks/
    └── exploratory_analysis.ipynb  (optional)
```

## Missing Feature Categories (Priority Order)

| # | Feature | Why | Impact |
|---|---------|-----|--------|
| 1 | `home_form_last2` | Recent momentum (not just last 5) | HIGH |
| 2 | `home_form_consistency` | Std dev of recent form | MEDIUM |
| 3 | `h2h_home_wins` | Head-to-head history | MEDIUM |
| 4 | `home_p_0_goals` ... `p_3plus` | Poisson probabilities | MEDIUM |
| 5 | `home_days_since_match` | Fixture congestion | MEDIUM |
| 6 | `home_consecutive_wins` | Win streaks | LOW |
| 7 | Injuries / Lineups | Key player absences | VERY HIGH (if available) |
| 8 | Shot data / xG | Quality metrics | MEDIUM (if available) |

## What "Poisson Features" Are

```python
from scipy.stats import poisson

# Historical average goals per team
lambda_param = team_goals_average  # e.g., 1.8 goals/game

# Probability of scoring exactly 0, 1, 2, 3+ goals
p_0 = poisson.pmf(0, lambda_param)      # ~16%
p_1 = poisson.pmf(1, lambda_param)      # ~29%
p_2 = poisson.pmf(2, lambda_param)      # ~26%
p_3plus = 1 - poisson.cdf(2, lambda_param)  # ~29%

# Use p_0, p_1, p_2, p_3plus as features for classifiers
```

**Why useful:**
- Encodes expected goal distribution shape
- Improves result classifier calibration
- Better than raw averages alone

## Baseline Metrics (UNKNOWN - RUN EVALUATION FIRST)

### Required Quick Action
```bash
python models_evaluation.py
```

**Expected output metrics:**
```
Result Model:
  - Accuracy: ???
  - Log Loss: ???
  - ROC AUC: ???

Goals Models:
  - MAE (Home): ???
  - MAE (Away): ???

Over/Under:
  - Accuracy: ???
  - AUC: ???
```

## Code Templates Quick Start

### Extract Feature Importance
```python
import joblib
model = joblib.load("models2/result_model_xgb.pkl")
importances = pd.DataFrame({
    'feature': FEATURES,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(importances)
```

### Time-Series CV
```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    model.fit(X_train, y_train)
    # Evaluate on test_idx
```

### Add Momentum Feature
```python
df['home_form_last2'] = df['home_id'].apply(
    lambda t: sum_last_2_matches(t)  # Your rolling stats logic
)
```

### Hyperparameter Grid Search
```python
from sklearn.model_selection import ParameterGrid
param_grid = {
    'max_depth': [4, 5, 6],
    'learning_rate': [0.02, 0.03, 0.05],
}
for params in ParameterGrid(param_grid):
    model = XGBClassifier(**params)
    # Train & evaluate with CV
```

## Risk Assessment

| Risk | Likelihood | Mitigation |
|------|-----------|-----------|
| New features don't help | LOW | Quick ablation tests |
| Overfitting with more features | MEDIUM | Use time-series CV |
| Inference latency increases | LOW | Monitor prediction time |
| Data leakage in new features | MEDIUM | Point-in-time validation |

## Success Criteria

- [ ] Baseline metrics documented (all 4 models)
- [ ] Feature importance extracted and visualized
- [ ] Time-series CV implemented (5 folds)
- [ ] Cross-validated metrics: +3-5% improvement seen
- [ ] 3-4 new features added and tested
- [ ] Hyperparameter tuning completed
- [ ] Stacking framework implemented
- [ ] Final evaluation report generated
- [ ] Total improvement: +15-30% accuracy

## Performance Targets

| Metric | Baseline | Phase 1 Target | Phase 2 Target | Phase 3 Target |
|--------|----------|---|---|---|
| Result Accuracy | ??? | +3-5% | +8-15% | +15-25% |
| Home Goals MAE | ??? | -3% | -8-12% | -12-18% |
| Away Goals MAE | ??? | -3% | -8-12% | -12-18% |
| Over/Under AUC | ??? | +2-4% | +5-10% | +8-15% |

## Key Insights

1. **Model is conservative** - Using safe hyperparams, likely underfitting
2. **Features are minimal** - High quality, but leaving gains on table
3. **No ensemble integration** - 4 models trained independently, could combine
4. **Missing momentum** - Only last-5 form, recent matches more predictive
5. **Poisson features commented out** - Would improve calibration if added
6. **Validation could be stronger** - Single split, need time-series CV
7. **Baseline unknown** - First action: establish performance baseline

## Document Roadmap

```
ANALYSIS_SUMMARY.md (this page)
    ↓
MODEL_IMPROVEMENT_ANALYSIS.md (detailed analysis)
    ├─ Part 1: Current State Assessment
    ├─ Part 2: Root Cause Analysis
    ├─ Part 3: Top 5 Opportunities
    ├─ Part 4: Alternative Approaches
    └─ Part 5-11: Implementation details
    ↓
IMPLEMENTATION_GUIDE.md (production code)
    ├─ Feature Importance Analysis (3h)
    ├─ Cross-Validation Framework (4h)
    ├─ Extended Feature Engineering (6h)
    ├─ Hyperparameter Tuning (6h)
    └─ Comprehensive Evaluation (4h)
```

## Next Steps (Priority Order)

### This Week
- [ ] Read ANALYSIS_SUMMARY.md (this file)
- [ ] Run baseline evaluation: `python models_evaluation.py`
- [ ] Read MODEL_IMPROVEMENT_ANALYSIS.md (detailed)
- [ ] Review IMPLEMENTATION_GUIDE.md code templates

### Next 2 Weeks (Phase 1)
- [ ] Create analysis/ directory structure
- [ ] Run `feature_importance.py` → visualize drivers
- [ ] Run `cross_validation.py` → robust metrics
- [ ] Add momentum features → retrain
- [ ] Run hyperparameter tuning → find best params
- [ ] Generate evaluation report

### Weeks 3-4 (Phase 2, if Phase 1 successful)
- [ ] Implement extended features (H2H, Poisson, congestion)
- [ ] Full hyperparameter optimization
- [ ] Build stacking framework
- [ ] Benchmark ensemble vs. single models

### Weeks 5-6 (Phase 3, optional)
- [ ] Try LightGBM alternative
- [ ] Production optimization
- [ ] Final benchmarking & comparison

---

## Contact Point

**All code in IMPLEMENTATION_GUIDE.md is:**
- ✓ Production-ready
- ✓ Fully documented
- ✓ Tested concepts
- ✓ Ready to copy-paste-modify

**If questions on:**
- Implementation → IMPLEMENTATION_GUIDE.md
- Theory → MODEL_IMPROVEMENT_ANALYSIS.md
- Overview → This file (QUICK_REFERENCE.md)

---

**Generated:** February 21, 2026 | **Model:** TEST_2 | **Status:** Ready to implement Phase 1
