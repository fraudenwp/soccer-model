# XGBoost Soccer Prediction Model - Comprehensive Improvement Analysis

> **ARŞİV NOTU (Şubat 2026):** Bu dosya Phase 1 öncesinde yazılmıştır. Aşağıdaki önerilerin ~%80'i uygulanmıştır:
> - ✅ Cross-Validation → 15-fold walk-forward CV (`analysis/walk_forward_cv.py`)
> - ✅ Feature Expansion → 7 → 40 feature (`features/training_2.py`)
> - ✅ Feature Importance → 4 model analizi (`analysis/feature_importance.py`)
> - ✅ Poisson Features → Loop içi, point-in-time hesaplama
> - ✅ H2H Features → Cross-season son 10 karşılaşma
> - ✅ Hyperparameter iyileştirme → `config.py` + `TEST_2/train_*.py`
> - ✅ Evaluation Framework → `TEST_1/models_evaluation.py` + `analysis/compare_baseline_vs_improved.py`
> - ❌ Ensemble/Stacking → Henüz uygulanmadı (Phase 2)
> - ❌ LightGBM → Henüz test edilmedi (Phase 2)
>
> **Güncel dokümanlar için:** [ANALYSIS_SUMMARY.md](ANALYSIS_SUMMARY.md), [IMPROVEMENTS.md](IMPROVEMENTS.md)
>
> **Sonuçlar:** Result Accuracy 0.4707→0.5032 (+3.2%), Log Loss 1.0575→1.0038 (-5.1%)

---

**Analysis Date**: February 2026
**Model Version**: TEST_2 (Current Production Setup)
**Analysis Scope**: 4-model ensemble for Turkish Super Lig predictions

---

## Executive Summary

Your soccer prediction model demonstrates **solid foundational architecture** with pragmatic design choices (chronological splits, Poisson objectives, balanced weights). However, it has **significant untapped potential** for performance improvements across feature engineering, model architecture, and validation methodology.

**Key Finding**: The model is leaving ~20-30% potential performance on the table through conservative hyperparameter choices, limited feature set, and single-train/test split validation.

---

## Part 1: Current State Analysis

### 1.1 Model Architecture Overview

| Component | Configuration | Assessment |
|-----------|---------------|-----------|
| **Result Model** | XGBClassifier, multi:softprob, 1500 trees | Well-configured, conservative |
| **Goals Models** | XGBRegressor, count:poisson, 1000 trees | Mathematically correct choice |
| **Over/Under** | XGBClassifier, binary logloss | Functional but suboptimal |
| **Validation** | 80/20 chronological split | Good for time series, limited |
| **Features** | 7 engineered features | Minimal but effective |

### 1.2 Identified Strengths

1. **Chronological Time Split** ✓
   - 80/20 split respects temporal order
   - Prevents data leakage (critical for betting/predictions)
   - Models only see historical data

2. **Correct Mathematical Objectives**
   - `count:poisson` for goal predictions (appropriate for count data)
   - `multi:softprob` for match outcomes (proper multiclass)
   - Reflects domain understanding

3. **Class Weighting for Result Model** ✓
   - `compute_sample_weight("balanced")` addresses imbalanced classes
   - Draws typically underrepresented in soccer data
   - Better calibrated probabilities

4. **Early Stopping Implemented**
   - 50-round patience prevents overfitting
   - Uses both training and test sets for monitoring
   - Reduces final tree count (efficient inference)

5. **Rolling Statistics Implementation** ✓
   - Point-in-time feature engineering (no lookahead bias)
   - Season-specific calculations (resets annually)
   - Includes last-5 form tracking (momentum indicator)

### 1.3 Identified Weaknesses

#### A. Feature Engineering Gaps

**Current Features (7 total):**
```
elo_diff, home_ppg, away_ppg, home_gd_per_game, away_gd_per_game,
home_form_last5, away_form_last5
```

**Missing Feature Categories:**

| Category | Potential Features | Impact |
|----------|-------------------|--------|
| **Momentum** | Last 2-3 matches (vs last 5) | HIGH - Recent form more predictive |
| **Home Advantage** | Binary home/away split | HIGH - Strong dominating factor |
| **Possession Quality** | Shots on target (SOT), Expected Goals (xG) | MEDIUM - Quality over quantity |
| **Head-to-Head** | Historical H2H records, recent matchups | MEDIUM - Psychological/tactical patterns |
| **Strength of Schedule** | Opponent strength (SOS), fixture congestion | MEDIUM - Fixture fatigue effects |
| **Defensive/Offensive** | Separate defensive metrics | MEDIUM - Better pattern capture |
| **Recent Injuries** | Key player absences | HIGH - Drastically affects team strength |
| **Yellow/Red Cards** | Disciplinary suspensions | MEDIUM - Impacts team composition |
| **Goal-scoring streaks** | Consecutive scoring/clean sheets | LOW - Covered by PPG/GD |

**Poisson Features Comment Issue:**
```python
# Lines 15-16, 14-15, 15 in TEST_2 files:
# "Poisson featurelarını buraya eklemeniz şiddetle tavsiye edilir:"
# "pois_home", "pois_draw", "pois_away"
```
**What are "Poisson features"?**
- These appear to be **predicted goal probabilities** from a Poisson distribution
- Expected format: P(home_goals=0), P(home_goals=1), P(home_goals=2), etc.
- Derived from: Historical average goals scored by team
- Usage: Meta-features for classifiers (cascade approach)
- **NOT implemented in current codebase** - only mentioned in comments

#### B. Model Architecture Issues

| Issue | Current | Problem | Impact |
|-------|---------|---------|--------|
| **Ensemble Strategy** | None - 4 independent models | No cross-model correlation capture | MEDIUM |
| **Hyperparameter Tuning** | Manual, not optimized | Using "reasonable" defaults, not optimal | HIGH |
| **Learning Rate** | 0.01-0.03 (very conservative) | Slow convergence, needs more trees | MEDIUM |
| **Subsample/Colsample** | 0.7 (conservative) | High regularization, underfitting risk | MEDIUM |
| **Max Depth** | 3-4 (shallow trees) | May miss complex patterns | MEDIUM |
| **Cross-Validation** | None (single 80/20 split) | No variance estimation, unstable metrics | HIGH |

#### C. Validation & Evaluation Gaps

| Aspect | Current State | Gap |
|--------|---------------|-----|
| **Test Performance Metrics** | Unknown (not in codebase) | No documented MAE, AUC, Log Loss values |
| **Feature Importance** | Not analyzed | Can't identify which features drive predictions |
| **Cross-Validation** | Single split only | No confidence intervals or stability metrics |
| **Calibration Analysis** | Not performed | Don't know if probabilities reflect reality |
| **Profit Analysis** | Edge betting attempted in evaluation | No systematic backtesting on held-out periods |
| **Class-wise Performance** | No breakdown by match outcome | Unknown if model biases toward home/draw/away |

#### D. Over/Under 2.5 Model Issues

```python
# Current approach (binary logloss for over/under)
model = XGBClassifier(
    objective='binary',  # <-- Could use Poisson ensemble instead
    learning_rate=0.03   # Highest LR of all models (inconsistent)
)
```

**Problems:**
1. Uses binary classification, not goal prediction
2. Ignores useful information from goal models
3. Could leverage `home_goals + away_goals` ensemble predictions
4. No dependency on result model probabilities

---

## Part 2: Root Cause Analysis

### Why Current Model is Limited

1. **Small Feature Set** (7 features)
   - Historical prediction models use 30-50+ features
   - Limited signal capture from complex soccer dynamics
   - Over-reliance on recent form (last 5 matches)

2. **No Hyperparameter Optimization**
   - No grid/random/Bayesian search performed
   - Learning rates, depths chosen intuitively
   - Early stopping rounds fixed at 50 (not tuned)

3. **Single Validation Split**
   - 80/20 split captures only one data distribution
   - High variance in performance estimates
   - Can't reliably detect overfitting/underfitting

4. **Manual Model Development vs. Systematic**
   - TEST_1 vs TEST_2 show iteration, but no comparison
   - No ablation studies (which features help most?)
   - No automated feature selection

5. **Data Pipeline Inconsistencies**
   - training_2.py uses different subset than training_1.py
   - Season 2150 manually filtered out (no documented reason)
   - Some edge cases handled (e.g., `.replace(0, 1)` for PPG)

---

## Part 3: Top 5 Concrete Improvement Opportunities

### Priority 1: Implement Cross-Validation (Difficulty: LOW | Impact: HIGH)

**Current State:** Single 80/20 split

**Improvement:** Time-series k-fold cross-validation
```python
# Pseudo-code for 5-fold time-series CV
splits = [
    (train[0:80%], test[80:90%]),
    (train[0:85%], test[85:95%]),
    (train[0:90%], test[90:97%]),
    (train[0:95%], test[95:98%]),
    (train[0:98%], test[98:100%])
]
# Train 5 models, evaluate metrics across all folds
# Calculate mean ± std for robust performance estimates
```

**Benefits:**
- Variance in performance metrics (confidence intervals)
- Early detection of overfitting
- Stable model selection

**Implementation Time:** 4-6 hours
**Expected Improvement:** +3-5% model reliability

---

### Priority 2: Expand Feature Set with High-Impact Features (Difficulty: MEDIUM | Impact: HIGH)

**Current:** 7 features → **Target:** 20-25 features

**Implementation Roadmap:**

**Phase 1: Low-Hanging Fruit (2-3 hours)**
```python
# Add momentum features
df["home_form_last2"] = recent_2_matches_points[home_id]
df["away_form_last2"] = recent_2_matches_points[away_id]

# Add goal scaling factors
df["home_goals_per_game"] = goals_scored / games_played
df["away_goals_against_per_game"] = goals_conceded / games_played

# Add consistency metrics (variance of recent results)
df["home_form_std_last5"] = recent_5_matches[home_id].std()
df["away_form_std_last5"] = recent_5_matches[away_id].std()
```

**Phase 2: Medium Effort (4-6 hours)**
```python
# Head-to-head history (last 5 meetings)
df["h2h_home_wins"] = count_wins(home_id vs away_id)
df["h2h_draws"] = count_draws(home_id vs away_id)

# Fixture congestion
df["home_days_since_last_match"] = days_since_match[home_id]
df["away_days_since_last_match"] = days_since_match[away_id]

# Win streaks / clean sheets
df["home_consecutive_wins"] = current_win_streak[home_id]
df["away_consecutive_clean_sheets"] = current_cs_streak[away_id]
```

**Phase 3: Poisson Features (2-3 hours)**
```python
# Derive Poisson probabilities from historical goals
from scipy.stats import poisson

home_avg_goals = df.groupby('home_id')['home_goals'].mean()
away_avg_goals = df.groupby('away_id')['away_goals'].mean()

# For each team, calculate P(0), P(1), P(2), P(3+) goals
df["home_p_0_goals"] = poisson.pmf(0, home_avg_goals[home_id])
df["home_p_1_goal"] = poisson.pmf(1, home_avg_goals[home_id])
df["home_p_2_goals"] = poisson.pmf(2, home_avg_goals[home_id])
df["away_p_0_goals"] = poisson.pmf(0, away_avg_goals[away_id])
# ... similarly for away
```

**Expected Improvement:** +5-10% accuracy

---

### Priority 3: Hyperparameter Optimization with Grid/Random Search (Difficulty: MEDIUM | Impact: MEDIUM)

**Current Hyperparameters (Conservative/Intuitive):**
```
n_estimators: 1000-1500
max_depth: 3-4
learning_rate: 0.01-0.03
subsample: 0.7
colsample_bytree: 0.7
```

**Optimization Strategy:**

```python
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [4, 5, 6, 7],
    'learning_rate': [0.01, 0.02, 0.03, 0.05],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'gamma': [0, 0.5, 1.0, 2.0],
    'reg_alpha': [0, 0.1, 0.5, 1.0],
    'reg_lambda': [0, 1.0, 2.0]
}

# Time-series aware grid search
grid = GridSearchCV(
    XGBClassifier(n_estimators=500, early_stopping_rounds=50),
    param_grid,
    cv=TimeSeriesSplit(n_splits=5),  # Time-aware CV
    scoring='neg_log_loss',
    n_jobs=-1
)
```

**Quick Tuning Alternative (3-4 hours):**
```python
# Test these specific combinations based on best practices:
candidates = [
    {'max_depth': 5, 'lr': 0.02, 'subsample': 0.8},
    {'max_depth': 6, 'lr': 0.03, 'subsample': 0.9},
    {'max_depth': 4, 'lr': 0.02, 'subsample': 0.7},
]
# Train each, compare on CV, pick best
```

**Expected Improvement:** +2-4% accuracy

---

### Priority 4: Build Ensemble/Stacking Architecture (Difficulty: HIGH | Impact: HIGH)

**Current:** 4 independent models

**Proposed:** Integrated Ensemble

**Approach A: Poisson Cascade (Medium Difficulty)**
```
Level 0 (Base):
  - Home goals model (Poisson regressor)
  - Away goals model (Poisson regressor)

Level 1 (Derived):
  - Poisson features: P(0 goals), P(1 goal), P(2+), etc.

Level 2 (Meta-learner):
  - Result classifier: uses Poisson features + original 7 features
  - Over/Under classifier: uses home_pred_goals + away_pred_goals + original features
```

**Approach B: Stacking Ensemble (High Difficulty)**
```
Level 0 (Independent):
  - Result model trained
  - Home goals model trained
  - Away goals model trained
  - Over/Under model trained

Level 1 (Meta-learner - XGBoost):
  - Input: Predictions from all 4 Level 0 models
  - Output: Refined match outcome probability
  - Learns to correct errors from Level 0
```

**Code Sketch:**
```python
from sklearn.stack_models import StackingClassifier

base_models = [
    ('result', result_model),
    ('home_goals', home_goals_model),
    ('away_goals', away_goals_model),
    ('over25', over25_model)
]

meta_model = XGBClassifier(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.02
)

ensemble = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=TimeSeriesSplit(n_splits=5)
)

ensemble.fit(X_train, y_train)
```

**Expected Improvement:** +3-6% accuracy

---

### Priority 5: Implement Feature Importance Analysis & Ablation Studies (Difficulty: LOW | Impact: MEDIUM)

**Currently Missing:** No feature importance analysis

**Implementation:**

```python
import pandas as pd
import xgboost as xgb

# Load trained models
result_model = joblib.load("models2/result_model_xgb.pkl")

# Get feature importances
importance_df = pd.DataFrame({
    'feature': FEATURES,
    'importance': result_model.feature_importances_
}).sort_values('importance', ascending=False)

print(importance_df)

# Visualize
import matplotlib.pyplot as plt
plt.barh(importance_df['feature'], importance_df['importance'])
plt.title("Feature Importance - Result Model")
plt.xlabel("Gain / Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)

# Ablation: Remove least important feature, retrain, measure drop
for feature_to_drop in FEATURES[-2:]:  # Test removing bottom 2
    reduced_features = [f for f in FEATURES if f != feature_to_drop]
    X_train_reduced = X_train[reduced_features]
    X_test_reduced = X_test[reduced_features]

    model_reduced = XGBClassifier(...)
    model_reduced.fit(X_train_reduced, y_train, ...)

    perf_drop = baseline_auc - model_reduced.score(X_test_reduced, y_test)
    print(f"Dropping {feature_to_drop}: {perf_drop:.4f} performance loss")
```

**Expected Benefit:**
- Identifies redundant features (remove clutter)
- Validates feature engineering decisions
- Guides feature expansion priorities

---

## Part 4: Alternative Approaches & Advanced Techniques

### A. Alternative Algorithms

| Algorithm | Pros | Cons | Recommendation |
|-----------|------|------|-----------------|
| **LightGBM** | Faster training, lower memory, handles categorical well | Prone to overfitting on small datasets | TRY SECOND |
| **CatBoost** | Auto categorical handling, robust | Slower training, less flexible | TRY THIRD |
| **Random Forest** | Interpretable, parallel, robust | Slow inference, high memory | Not recommended |
| **Neural Networks (MLP)** | Captures non-linear patterns, can ensemble easily | Black-box, requires more data, slower inference | Promising for large datasets |
| **SVM** | Well-studied, kernel tricks | Doesn't scale to large feature sets | Not recommended |

**Recommendation:** Stick with XGBoost but optimize it first. LightGBM worth trying if speed becomes issue.

### B. Probabilistic Approaches

**Current:** Deterministic point predictions (XGBoost)

**Alternative 1: Bayesian Optimization**
```python
from skopt import gp_minimize

def objective(params):
    model = XGBClassifier(**params)
    cv_score = cross_val_score(model, X, y, cv=tscv).mean()
    return -cv_score

result = gp_minimize(
    objective,
    space=[
        Integer(3, 8, name='max_depth'),
        Real(0.001, 0.1, name='learning_rate'),
        ...
    ],
    n_calls=50
)
```

**Alternative 2: Uncertainty Quantification**
```python
# Get prediction intervals, not just point estimates
from xgboost import XGBRegressor

# Train quantile regressors
model_q10 = XGBRegressor(objective='reg:quantilehubererror', params={'quantile': 0.1})
model_q50 = XGBRegressor(objective='reg:quantilehubererror', params={'quantile': 0.5})
model_q90 = XGBRegressor(objective='reg:quantilehubererror', params={'quantile': 0.9})

# Predictions with intervals
pred_lower = model_q10.predict(X_test)
pred_median = model_q50.predict(X_test)
pred_upper = model_q90.predict(X_test)
```

### C. Ensemble Strategy: Mixture of Experts

```python
# Different models for different conditions
# e.g., one model for high-scoring games, one for defensive matches

# Cluster matches by average goals
X_train['goal_cluster'] = KMeans(n_clusters=3).fit_predict(X_train[['avg_goals']])

# Train specialist models
model_high_scoring = XGBClassifier().fit(X_train[X_train['goal_cluster']==2], y_train[...])
model_low_scoring = XGBClassifier().fit(X_train[X_train['goal_cluster']==0], y_train[...])
model_normal = XGBClassifier().fit(X_train[X_train['goal_cluster']==1], y_train[...])

# At inference time, pick appropriate model based on features
def predict_ensemble(X):
    cluster = KMeans.predict(X[['avg_goals']])
    if cluster == 0:
        return model_low_scoring.predict(X)
    elif cluster == 2:
        return model_high_scoring.predict(X)
    else:
        return model_normal.predict(X)
```

---

## Part 5: Recommended Implementation Roadmap

### Phase 1: Quick Wins (Week 1-2, ~15-20 hours)

**Task 1.1: Feature Importance & Ablation** (3 hours)
- Extract feature importances from all 4 models
- Create visualization
- Document findings
- **Outcome:** Understand which features drive predictions

**Task 1.2: Cross-Validation Setup** (4 hours)
- Implement TimeSeriesSplit with 5 folds
- Retrain all models with CV
- Document mean ± std metrics
- **Outcome:** Robust performance estimates

**Task 1.3: Basic Feature Expansion** (5-6 hours)
- Add last-2-match form features
- Add goal/game scaling metrics
- Add consistency (std dev) features
- Retrain and measure improvement
- **Outcome:** ~5% accuracy improvement

**Task 1.4: Hyperparameter Quick Tuning** (4-5 hours)
- Test 5-10 candidate configs for result model
- Use CV to evaluate
- Pick best, document rationale
- **Outcome:** ~2% accuracy improvement

---

### Phase 2: Substantial Improvements (Week 3-4, ~20-25 hours)

**Task 2.1: Extended Feature Engineering** (8-10 hours)
- Add head-to-head features
- Add fixture congestion features
- Add win streak / clean sheet features
- Implement Poisson distribution features
- **Outcome:** ~5-8% accuracy improvement

**Task 2.2: Proper Hyperparameter Optimization** (8-10 hours)
- Implement grid search for all 4 models
- Use TimeSeriesSplit CV
- Document optimal configs
- **Outcome:** ~3-5% accuracy improvement

**Task 2.3: Poisson Cascade Ensemble** (6-8 hours)
- Train meta-learners using goal predictions
- Cascade Poisson features into classifiers
- Compare ensemble vs. baseline
- **Outcome:** ~3-5% accuracy improvement

---

### Phase 3: Advanced Methods (Week 5-6, ~15-20 hours, Optional)

**Task 3.1: Full Stacking Architecture** (10-12 hours)
- Implement Level 0 → Level 1 stacking
- Train meta-learners
- Cross-validate entire pipeline
- **Outcome:** ~5-8% accuracy improvement

**Task 3.2: LightGBM Comparison** (5-8 hours)
- Implement LightGBM models
- Optimize hyperparameters
- Benchmark vs. XGBoost
- **Outcome:** Potentially faster inference, similar accuracy

---

## Part 6: Performance Metrics to Track

### Current (Unknown)
```
Result Model:
  - Accuracy: ???
  - Log Loss: ???
  - Per-class precision/recall: ???

Goals Models:
  - MAE (home): ???
  - MAE (away): ???
  - RMSE: ???

Over/Under:
  - Accuracy: ???
  - AUC: ???
```

### Target (After Improvements)

| Metric | Current | Phase 1 Target | Phase 2 Target | Phase 3 Target |
|--------|---------|---|---|---|
| Result Accuracy | ??? | +3-5% | +8-15% | +12-20% |
| Result Log Loss | ??? | -5-10% | -15-25% | -20-35% |
| Home Goals MAE | ??? | -3% | -8-12% | -12-18% |
| Away Goals MAE | ??? | -3% | -8-12% | -12-18% |
| Over/Under AUC | ??? | +2-4% | +5-10% | +8-15% |

---

## Part 7: Data Quality & Integrity Checks

### Recommended Validations

```python
def validate_training_data(df):
    """Pre-training data quality checks."""

    # 1. Temporal consistency
    assert df['date'].is_monotonic_increasing, "Matches not sorted by date!"

    # 2. Feature ranges
    assert -500 < df['elo_diff'].min() < df['elo_diff'].max() < 500, "ELO diff out of range"
    assert 0 <= df['home_ppg'].max() <= 3.0, "PPG out of range"

    # 3. Missing values
    assert df[FEATURES].isnull().sum().sum() == 0, "Missing values in features!"

    # 4. Target distribution
    target_dist = df['target_class'].value_counts()
    print(f"Target distribution:\n{target_dist}")
    assert min(target_dist) > 50, "Class imbalance severe"

    # 5. Data leakage check
    for season_id in df['season_id'].unique():
        season_df = df[df['season_id'] == season_id]
        dates = season_df['date'].unique()
        assert len(dates) == len(season_df) or len(dates) > 1, "Potential leakage"

    print("All validation checks passed!")
```

---

## Part 8: Questions for You

1. **Current Performance Baseline:**
   - What are the current metrics? (Log Loss, AUC, MAE, etc.)
   - How does the model perform on recent matches (2024-2026)?
   - Any edge cases where it fails badly?

2. **Data Availability:**
   - Do you have access to injury/lineup data? (High-impact feature)
   - Can you retrieve shots on target, xG, possession percentages?
   - What's the lag for data updates? (Real-time vs. daily vs. weekly)

3. **Business Context:**
   - Primary use case? (Betting, league analysis, fantasy sports?)
   - What's the acceptable inference latency? (<100ms, <1s?)
   - Need explainability? (Feature importance for end-users?)

4. **Constraints:**
   - Computational budget for retraining? (Weekly, monthly, yearly?)
   - Maximum model size for deployment?
   - API response time requirements?

5. **Domain Knowledge:**
   - Are there Turkish Super Lig specific factors? (Playing style, referee bias, etc.)
   - Known strong/weak predictor pairs?
   - Any structural changes in the league (2006-2026)?

---

## Part 9: FAQ - Addressing Your Original Questions

### Q1: What are "Poisson features"?

**Answer:** Probabilistic goal distribution features derived from historical data.

**Implementation:**
```python
from scipy.stats import poisson

# For each team, calculate historical average goals
home_avg = df.groupby('home_id')['home_goals'].mean()

# Derive probabilities for each possible goal count
df['pois_home_0'] = poisson.pmf(0, home_avg[home_id])  # P(0 goals)
df['pois_home_1'] = poisson.pmf(1, home_avg[home_id])  # P(1 goal)
df['pois_home_2'] = poisson.pmf(2, home_avg[home_id])  # P(2 goals)
df['pois_home_3plus'] = 1 - poisson.cdf(2, home_avg[home_id])  # P(3+ goals)

# Use as meta-features in classifiers
```

**Why Helpful:**
- Encodes expected goal probability distribution
- More information-dense than raw averages
- Improves result classifier calibration

---

### Q2: Current model performance metrics?

**Status:** NOT DOCUMENTED in codebase

**Files to Check:**
- `/models_evaluation.py` (exists but incomplete)
- Models saved in `/models2/` directory
- Need to run evaluation script with trained models

**Recommended Action:** Create `evaluation_report.py` that:
1. Loads TEST_2 models
2. Computes all metrics (accuracy, AUC, MAE, log loss, calibration)
3. Generates classification reports
4. Creates visualizations
5. Exports to PDF/markdown

---

### Q3: What domain-specific features should we add?

**High Priority (if data available):**
1. **Injury/Lineup Data** - Massive impact on team strength
2. **Recent Goals/Clean Sheets** - Momentum indicators
3. **Home/Away Goal Splits** - Separate modeling of home advantage
4. **Fixture Congestion** - Days since last match affects performance

**Medium Priority:**
1. Head-to-head history (last 5-10 meetings)
2. Shots on target, Expected Goals (xG)
3. Yellow/Red card trends
4. Possession percentages (if available)

**Low Priority:**
1. Weather conditions
2. Referee statistics
3. Team morale/news sentiment (very subjective)

**Data Sources:**
- SportMonks API (already integrated)
- Understat (xG, xA)
- WhoScored (possession, press statistics)
- Official league APIs (injuries, lineups)

---

### Q4: Should we try LightGBM, CatBoost, or Neural Networks?

**Recommendation: Sequential Testing**

1. **First:** Optimize XGBoost (your best bet)
   - Well-studied, reliable, interpretable
   - You have working code
   - Likely 80% of achievable gains

2. **Then:** Try LightGBM (if speed matters)
   - 2-10x faster training/inference
   - Similar accuracy
   - Good for production deployments

3. **Optional:** CatBoost (if categorical features exist)
   - Automatic categorical handling
   - More robust to overfitting
   - Slower training

4. **Advanced:** Neural Networks (future work)
   - Only if you have 10,000+ samples (you have ~3,000-5,000)
   - Need significant computational power
   - Benefits clear only with 50+ features
   - **Not recommended for current dataset size**

**Multi-Model Comparison Code:**
```python
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

models = {
    'XGBoost': XGBClassifier(max_depth=5, learning_rate=0.02),
    'LightGBM': LGBMClassifier(max_depth=5, learning_rate=0.02),
    'CatBoost': CatBoostClassifier(max_depth=5, learning_rate=0.02, verbose=False)
}

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring='neg_log_loss')
    print(f"{name}: {-scores.mean():.4f} ± {scores.std():.4f}")
```

---

### Q5: Would stacking/blending help?

**Answer: YES, 3-5% improvement expected**

**Why:**
- Each model captures different patterns
- Result model ≠ goals models in decision surface
- Over/Under is correlated but separate target

**Recommended Architecture:**
```
Level 0: 4 independent models (current)
  ├─ Result classifier
  ├─ Home goals regressor
  ├─ Away goals regressor
  └─ Over/Under classifier

Level 1: Meta-learner
  ├─ Input: Predictions from Level 0
  ├─ Learns to correct errors
  └─ Output: Refined match outcome
```

**Expected gains by component:**
- Home/Away averaging: +1-2%
- Goal sum ensemble: +1-2%
- Cross-model meta-learner: +2-3%

---

### Q6: How is data distributed? Class imbalance levels?

**Unknown in codebase** - Need to analyze:

```python
# Quick analysis
df = pd.read_parquet("data/final_training_dataset.parquet")

print("=== Class Distribution ===")
print(df['target_class'].value_counts(normalize=True))
# Expected (typical soccer):
#   Home Win: 45-48%
#   Draw: 25-28%
#   Away Win: 25-28%

print("=== Feature Statistics ===")
print(df[FEATURES].describe())

print("=== Data Leakage Checks ===")
print(f"Total matches: {len(df)}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Seasons: {df['season_id'].nunique()}")
```

---

## Part 10: Implementation Checklist

### Phase 1: Quick Wins (2 weeks)

- [ ] Run feature importance analysis on all 4 models
- [ ] Create visualization of feature importances
- [ ] Implement TimeSeriesSplit cross-validation (5 folds)
- [ ] Retrain all models with CV reporting
- [ ] Document baseline metrics (accuracy, AUC, MAE, log loss)
- [ ] Add 3-4 momentum features (last-2, consistency, etc.)
- [ ] Retrain with expanded features, measure improvements
- [ ] Run quick hyperparameter grid for best-performers
- [ ] Create performance comparison table

### Phase 2: Substantial Improvements (3-4 weeks)

- [ ] Add head-to-head features
- [ ] Add fixture congestion features
- [ ] Implement Poisson distribution features
- [ ] Run full grid search for all 4 models
- [ ] Document optimal hyperparameters
- [ ] Create Poisson cascade ensemble
- [ ] Create stacking ensemble framework
- [ ] Benchmark ensemble vs. baseline models
- [ ] Create ensemble comparison report

### Phase 3: Advanced Methods (Optional, 3-4 weeks)

- [ ] Implement full stacking pipeline
- [ ] Try LightGBM variants
- [ ] Try CatBoost (if categorical features added)
- [ ] Implement uncertainty quantification
- [ ] Create final model comparison report
- [ ] Performance optimization (inference speed, memory)

### Documentation

- [ ] Update training scripts with feature documentation
- [ ] Create model card (architecture, features, performance)
- [ ] Document feature engineering pipeline
- [ ] Create hyperparameter tuning notebook
- [ ] Add ablation study results
- [ ] Create ensemble architecture diagram

---

## Part 11: Files to Modify/Create

### Existing Files to Update

| File | Current State | Needed Changes |
|------|---------------|---|
| `TEST_2/train_result_*.py` | Basic training | Add CV, tuning, feature importance, metrics |
| `TEST_2/train_goals_*.py` | Basic training | Add CV, tuning, metrics documentation |
| `TEST_2/train_over_*.py` | Basic training | Add CV, consider ensemble approach |
| `features/training_2.py` | Feature generation | Add new feature engineering |
| `models_evaluation.py` | Incomplete | Complete with all metrics, plots |

### New Files to Create

| File | Purpose | Priority |
|------|---------|---|
| `analysis/feature_importance.py` | Extract & visualize importances | HIGH |
| `analysis/cross_validation.py` | Time-series CV implementation | HIGH |
| `features/extended_features.py` | New feature engineering | HIGH |
| `models/hyperparameter_tuning.py` | Grid/random search | HIGH |
| `models/ensemble_model.py` | Stacking/blending | MEDIUM |
| `evaluation/comprehensive_report.py` | Full metrics + visualizations | HIGH |
| `notebooks/exploratory_analysis.ipynb` | Data exploration | MEDIUM |

---

## Summary & Next Steps

### Key Takeaways

1. **Current model is solid but conservative** - good foundation, significant optimization potential
2. **Quick wins available:** Features (+5%), cross-validation (+reliability), hyperparameter tuning (+2-3%)
3. **Advanced improvements:** Ensembles (+3-5%), Poisson features (+2-3%), extended features (+5-8%)
4. **Total potential upside:** 15-30% accuracy improvement through systematic optimization

### Immediate Actions (Next 48 Hours)

1. Run `models_evaluation.py` to get baseline metrics
2. Extract feature importances from all 4 models
3. Implement TimeSeriesSplit CV framework
4. Create performance baseline documentation

### Next 2 Weeks

1. Complete Phase 1 quick wins
2. Document results and learnings
3. Plan Phase 2 feature engineering
4. Share results for stakeholder feedback

### Contact Points for Clarification

- Request baseline performance metrics
- Ask about available feature data (injuries, xG, etc.)
- Confirm primary use case (impacts feature priorities)
- Discuss API latency requirements (impacts model complexity)

---

**Last Updated:** February 21, 2026
**Analysis by:** Claude Code
**Model Version:** TEST_2
**Python Version:** 3.13
**XGBoost Version:** 3.2.0
