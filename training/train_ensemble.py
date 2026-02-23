"""
Ensemble/Stacking Training Pipeline.
Goals modelleri önce eğitilir, OOF tahminleri üretilir,
sonra result ve over25 modelleri meta-feature'lar ile eğitilir.

Mimari:
  1. Goals Models (base) → pred_home_goals, pred_away_goals
  2. Result Model (stacked) → goals tahminlerini ek feature olarak kullanır
  3. Over25 Model (stacked) → goals tahminlerini ek feature olarak kullanır

Çalıştırma: python TEST_2/train_ensemble.py
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ─── Paths ───
DATASET = "data/final_training_dataset_2.parquet"
MODELS_DIR = Path("models2")
MODELS_DIR.mkdir(exist_ok=True, parents=True)
PARAMS_PATH = MODELS_DIR / "best_hyperparameters.json"
PRUNED_PATH = MODELS_DIR / "pruned_features.json"

# ─── Feature Lists (Phase 2 — with venue + congestion) ───
RESULT_FEATURES = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg", "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0", "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    # Phase 2: Venue-specific
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    # Phase 2: Fixture congestion
    "home_days_rest", "away_days_rest", "rest_diff",
]

GOALS_FEATURES = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg", "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0", "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    # Phase 2: Venue-specific
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    # Phase 2: Fixture congestion
    "home_days_rest", "away_days_rest", "rest_diff",
]

# Meta-features added by stacking
META_FEATURES = ["pred_home_goals", "pred_away_goals", "pred_total_goals"]

# Over25 features: result features minus draw-rate features + meta
OVER_FEATURES = [
    f for f in RESULT_FEATURES
    if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                 "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
]


def _filter_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Filter to available features only."""
    return [f for f in features if f in df.columns]


def _load_best_params() -> dict:
    """Load Optuna-tuned hyperparameters if available, otherwise use defaults."""
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH) as f:
            params = json.load(f)
        print(f"  ✅ Optuna parametreleri yüklendi: {PARAMS_PATH}")
        return params
    print("  [~] Optuna parametreleri bulunamadı, varsayılan parametreler kullanılacak.")
    return {}


def _load_pruned_features() -> dict | None:
    """Load pruned feature lists if available (Phase 3)."""
    if PRUNED_PATH.exists():
        with open(PRUNED_PATH) as f:
            pruned = json.load(f)
        print(f"  ✅ Pruned features yüklendi: {PRUNED_PATH}")
        return pruned
    return None


# ═══════════════════════════════════════════════════════════
#  STEP 1: GOALS MODELS — Base Layer
# ═══════════════════════════════════════════════════════════

def _default_home_goals_params() -> dict:
    return {
        "objective": "count:poisson",
        "n_estimators": 1500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 7,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 80,
        "random_state": 42,
        "verbosity": 0,
    }


def _default_away_goals_params() -> dict:
    return {
        "objective": "count:poisson",
        "n_estimators": 1500,
        "max_depth": 5,
        "learning_rate": 0.01,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 3,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 80,
        "random_state": 42,
        "verbosity": 0,
    }


def generate_oof_predictions(df: pd.DataFrame, feats: list[str], best_params: dict) -> pd.DataFrame:
    """
    Walk-forward OOF prediction: Her sezon için önceki sezonlarla eğit, 
    o sezon için tahmin üret. Bu tahminler meta-feature olur.
    """
    print("\n" + "=" * 60)
    print("🔧 STEP 1: Goals OOF Predictions (Walk-Forward)")
    print("=" * 60)

    seasons = sorted(df["season_id"].unique())
    min_train = 3  # En az 3 sezon eğitim verisi gerekli

    # OOF prediction sütunları
    df["pred_home_goals"] = np.nan
    df["pred_away_goals"] = np.nan

    # Optuna or default params
    home_params = _default_home_goals_params()
    if "home_goals_model" in best_params:
        home_params.update(best_params["home_goals_model"])
        home_params["objective"] = "count:poisson"
        home_params.setdefault("early_stopping_rounds", 80)
        home_params.setdefault("random_state", 42)
        home_params.setdefault("verbosity", 0)

    away_params = _default_away_goals_params()
    if "away_goals_model" in best_params:
        away_params.update(best_params["away_goals_model"])
        away_params["objective"] = "count:poisson"
        away_params.setdefault("early_stopping_rounds", 80)
        away_params.setdefault("random_state", 42)
        away_params.setdefault("verbosity", 0)

    for i in range(min_train, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_idx = df["season_id"].isin(train_seasons)
        test_idx = df["season_id"] == test_season

        train_df = df.loc[train_idx]
        test_df = df.loc[test_idx]

        if len(test_df) < 5:
            continue

        # Home goals OOF
        hm = XGBRegressor(**home_params)
        hm.fit(
            train_df[feats], train_df["home_goals"],
            eval_set=[(test_df[feats], test_df["home_goals"])],
            verbose=False,
        )
        df.loc[test_idx, "pred_home_goals"] = hm.predict(test_df[feats])

        # Away goals OOF
        am = XGBRegressor(**away_params)
        am.fit(
            train_df[feats], train_df["away_goals"],
            eval_set=[(test_df[feats], test_df["away_goals"])],
            verbose=False,
        )
        df.loc[test_idx, "pred_away_goals"] = am.predict(test_df[feats])

        h_mae = mean_absolute_error(test_df["home_goals"], df.loc[test_idx, "pred_home_goals"])
        a_mae = mean_absolute_error(test_df["away_goals"], df.loc[test_idx, "pred_away_goals"])
        print(f"  Season {test_season}: Home MAE={h_mae:.4f} | Away MAE={a_mae:.4f}")

    # Derived meta-feature
    df["pred_total_goals"] = df["pred_home_goals"] + df["pred_away_goals"]

    # İlk birkaç sezonun OOF'u yok, onları düşür
    valid_count = df["pred_home_goals"].notna().sum()
    print(f"\n  OOF tahminleri: {valid_count}/{len(df)} satır ({valid_count/len(df)*100:.1f}%)")

    return df


def train_final_goals_models(df: pd.DataFrame, feats: list[str], best_params: dict):
    """Train final goals models on full training data."""
    print("\n" + "=" * 60)
    print("🏠 STEP 1b: Final Goals Models (Full Training)")
    print("=" * 60)

    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test = df.iloc[split:]

    # Home
    home_params = _default_home_goals_params()
    if "home_goals_model" in best_params:
        home_params.update(best_params["home_goals_model"])
        home_params["objective"] = "count:poisson"
        home_params.setdefault("early_stopping_rounds", 80)
        home_params.setdefault("random_state", 42)
        home_params.setdefault("verbosity", 0)

    hm = XGBRegressor(**home_params)
    hm.fit(
        train[feats], train["home_goals"],
        eval_set=[(test[feats], test["home_goals"])],
        verbose=100,
    )
    joblib.dump(hm, MODELS_DIR / "home_goals_model_xgb.pkl")

    # Away
    away_params = _default_away_goals_params()
    if "away_goals_model" in best_params:
        away_params.update(best_params["away_goals_model"])
        away_params["objective"] = "count:poisson"
        away_params.setdefault("early_stopping_rounds", 80)
        away_params.setdefault("random_state", 42)
        away_params.setdefault("verbosity", 0)

    am = XGBRegressor(**away_params)
    am.fit(
        train[feats], train["away_goals"],
        eval_set=[(test[feats], test["away_goals"])],
        verbose=100,
    )
    joblib.dump(am, MODELS_DIR / "away_goals_model_xgb.pkl")

    h_pred = hm.predict(test[feats])
    a_pred = am.predict(test[feats])
    print(f"\n  Home MAE: {mean_absolute_error(test['home_goals'], h_pred):.4f}")
    print(f"  Away MAE: {mean_absolute_error(test['away_goals'], a_pred):.4f}")


# ═══════════════════════════════════════════════════════════
#  STEP 2: RESULT MODEL — Stacked Layer
# ═══════════════════════════════════════════════════════════

def _default_result_params() -> dict:
    return {
        "objective": "multi:softprob",
        "num_class": 3,
        "n_estimators": 2000,
        "max_depth": 4,
        "learning_rate": 0.02,
        "gamma": 0.3,
        "min_child_weight": 5,
        "subsample": 0.75,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
        "early_stopping_rounds": 100,
        "eval_metric": ["mlogloss", "merror"],
        "random_state": 42,
        "verbosity": 0,
    }


def train_stacked_result_model(df: pd.DataFrame, feats: list[str], best_params: dict):
    """Train result model with base features + goals meta-features."""
    print("\n" + "=" * 60)
    print("🏆 STEP 2: Stacked Result Model")
    print("=" * 60)

    # Use base features + meta-features
    stacked_feats = feats + META_FEATURES
    stacked_feats = _filter_features(df, stacked_feats)
    print(f"  Features: {len(stacked_feats)} ({len(feats)} base + {len(stacked_feats)-len(feats)} meta)")

    # OOF olmayan satırları çıkar
    df_valid = df.dropna(subset=META_FEATURES).copy()
    print(f"  Valid rows (with OOF): {len(df_valid)}")

    split = int(len(df_valid) * 0.8)
    train = df_valid.iloc[:split]
    test = df_valid.iloc[split:]

    X_train = train[stacked_feats]
    y_train = train["target_class"]
    X_test = test[stacked_feats]
    y_test = test["target_class"]

    weights = compute_sample_weight(class_weight="balanced", y=y_train)

    # Params
    params = _default_result_params()
    if "result_model" in best_params:
        params.update(best_params["result_model"])
        params["objective"] = "multi:softprob"
        params["num_class"] = 3
        params.setdefault("early_stopping_rounds", 100)
        params.setdefault("eval_metric", ["mlogloss", "merror"])
        params.setdefault("random_state", 42)
        params.setdefault("verbosity", 0)

    model = XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        sample_weight=weights,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=100,
    )

    joblib.dump(model, MODELS_DIR / "result_model_xgb.pkl")

    # Evaluate
    y_proba = model.predict_proba(X_test)
    y_pred = y_proba.argmax(axis=1)

    print(f"\n{'='*60}")
    print("📊 RESULT MODEL — Evaluation")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["Away Win", "Draw", "Home Win"]))
    print(f"Log Loss: {log_loss(y_test, y_proba):.4f}")

    # Draw-boost optimization
    best_f1 = 0
    best_bias = 0.0
    for bias in np.arange(0.00, 0.12, 0.01):
        adjusted = y_proba.copy()
        adjusted[:, 1] += bias
        adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
        preds = adjusted.argmax(axis=1)
        macro_f1 = f1_score(y_test, preds, average="macro")
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_bias = bias

    print(f"\n🎯 Optimal draw_bias: {best_bias:.2f} (Macro F1: {best_f1:.4f})")

    adjusted = y_proba.copy()
    adjusted[:, 1] += best_bias
    adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
    y_pred_opt = adjusted.argmax(axis=1)
    print(classification_report(y_test, y_pred_opt, target_names=["Away Win", "Draw", "Home Win"]))

    cm = confusion_matrix(y_test, y_pred_opt)
    print("--- Confusion Matrix ---")
    print("           Pred:Away  Pred:Draw  Pred:Home")
    for k, label in enumerate(["Away Win", "Draw    ", "Home Win"]):
        print(f"  {label}  {cm[k]}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": stacked_feats,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n--- Top 15 Feature Importance ---")
    print(importance.head(15).to_string(index=False))

    # Save config
    config = {
        "draw_bias": float(best_bias),
        "features": stacked_feats,
        "meta_features": META_FEATURES,
        "stacking": True,
    }
    with open(MODELS_DIR / "result_model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  Model: {MODELS_DIR / 'result_model_xgb.pkl'}")
    print(f"  Config: {MODELS_DIR / 'result_model_config.json'}")

    return stacked_feats


# ═══════════════════════════════════════════════════════════
#  STEP 3: OVER/UNDER 2.5 MODEL — Stacked Layer
# ═══════════════════════════════════════════════════════════

def _default_over25_params() -> dict:
    return {
        "n_estimators": 1500,
        "max_depth": 4,
        "learning_rate": 0.02,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 80,
        "eval_metric": "logloss",
        "random_state": 42,
        "verbosity": 0,
    }


def train_stacked_over25_model(df: pd.DataFrame, base_feats: list[str], best_params: dict):
    """Train over/under model with base features + goals meta-features."""
    print("\n" + "=" * 60)
    print("⚽ STEP 3: Stacked Over/Under 2.5 Model")
    print("=" * 60)

    # Meta features added on top of over features
    stacked_feats = base_feats + META_FEATURES
    stacked_feats = _filter_features(df, stacked_feats)
    print(f"  Features: {len(stacked_feats)} ({len(base_feats)} base + {len(stacked_feats)-len(base_feats)} meta)")

    df_valid = df.dropna(subset=META_FEATURES).copy()
    df_valid["over25"] = (df_valid["home_goals"] + df_valid["away_goals"] > 2.5).astype(int)

    split = int(len(df_valid) * 0.8)
    train = df_valid.iloc[:split]
    test = df_valid.iloc[split:]

    X_train = train[stacked_feats]
    y_train = train["over25"]
    X_test = test[stacked_feats]
    y_test = test["over25"]

    ratio = float(np.sum(y_train == 0)) / max(np.sum(y_train == 1), 1)

    params = _default_over25_params()
    if "over25_model" in best_params:
        params.update(best_params["over25_model"])
        params.setdefault("early_stopping_rounds", 80)
        params.setdefault("eval_metric", "logloss")
        params.setdefault("random_state", 42)
        params.setdefault("verbosity", 0)
    # Override scale_pos_weight with actual ratio if not from Optuna
    if "over25_model" not in best_params:
        params["scale_pos_weight"] = ratio

    model = XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=100)

    joblib.dump(model, MODELS_DIR / "over25_model_xgb.pkl")

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n  Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"  ROC AUC:  {roc_auc_score(y_test, probs):.4f}")

    # Feature importance
    importance = pd.DataFrame({
        "feature": stacked_feats,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n--- Top 15 Feature Importance ---")
    print(importance.head(15).to_string(index=False))

    # Save config
    config = {
        "features": stacked_feats,
        "meta_features": META_FEATURES,
        "stacking": True,
    }
    with open(MODELS_DIR / "over25_model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  Model: {MODELS_DIR / 'over25_model_xgb.pkl'}")

    return stacked_feats


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("ENSEMBLE / STACKING TRAINING PIPELINE")
    print("=" * 60)

    df = pd.read_parquet(DATASET)
    print(f"Dataset: {len(df)} satır — {df['season_id'].nunique()} sezon")

    # Load Optuna params if available
    best_params = _load_best_params()

    # Load pruned features if available (Phase 3)
    pruned = _load_pruned_features()

    # Filter features to what's available — prefer pruned if exists
    if pruned:
        goals_feats = _filter_features(df, pruned["goals_features"])
        result_feats = _filter_features(df, pruned["result_features"])
        over_feats = _filter_features(df, pruned["over_features"])
        print(f"  📌 Pruned features: goals={len(goals_feats)}, result={len(result_feats)}, over={len(over_feats)}")
    else:
        goals_feats = _filter_features(df, GOALS_FEATURES)
        result_feats = _filter_features(df, RESULT_FEATURES)
        over_feats = _filter_features(df, OVER_FEATURES)
        print(f"  📌 Full features: goals={len(goals_feats)}, result={len(result_feats)}, over={len(over_feats)}")

    # STEP 1: Generate OOF predictions from goals models
    df = generate_oof_predictions(df, goals_feats, best_params)

    # STEP 1b: Train final goals models for inference
    train_final_goals_models(df, goals_feats, best_params)

    # STEP 2: Train stacked result model
    result_stacked_feats = train_stacked_result_model(df, result_feats, best_params)

    # STEP 3: Train stacked over/under model
    over_stacked_feats = train_stacked_over25_model(df, over_feats, best_params)

    print(f"\n{'='*60}")
    print("✅ ENSEMBLE PIPELINE TAMAMLANDI")
    print("=" * 60)
    print(f"  Goals features:  {len(goals_feats)}")
    print(f"  Result features: {len(result_stacked_feats)} (base + meta)")
    print(f"  Over25 features: {len(over_stacked_feats)} (base + meta)")
    print(f"  Models: {MODELS_DIR}")


if __name__ == "__main__":
    main()
