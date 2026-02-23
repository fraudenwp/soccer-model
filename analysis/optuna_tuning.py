"""
Optuna Bayesian Hyperparameter Tuning with Walk-Forward CV.
Her model için en iyi hyperparametreleri bulur.
Çalıştırma: python analysis/optuna_tuning.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─── Paths ───
DATASET = "data/final_training_dataset_2.parquet"
OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
BEST_PARAMS_PATH = Path("models2/best_hyperparameters.json")

# ─── Feature lists (Phase 2 — 52 features) ───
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

MIN_TRAIN_SEASONS = 5


def _filter_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Filter features to only those available in the dataset."""
    available = [f for f in features if f in df.columns]
    missing = set(features) - set(available)
    if missing:
        print(f"  [~] Eksik feature'lar atlanıyor: {missing}")
    return available


# ═══════════════════════════════════════════════════════════
#  RESULT MODEL TUNING
# ═══════════════════════════════════════════════════════════

def _result_objective(trial: optuna.Trial, df: pd.DataFrame, feats: list[str]) -> float:
    """Walk-forward CV objective for result model. Minimize negative accuracy."""
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "n_estimators": trial.suggest_int("n_estimators", 500, 3000, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 15),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "early_stopping_rounds": 100,
        "eval_metric": "mlogloss",
        "random_state": 42,
        "verbosity": 0,
    }

    seasons = sorted(df["season_id"].unique())
    scores = []

    for i in range(MIN_TRAIN_SEASONS, len(seasons)):
        train_df = df[df["season_id"].isin(seasons[:i])]
        test_df = df[df["season_id"] == seasons[i]]
        if len(test_df) < 10:
            continue

        weights = compute_sample_weight(class_weight="balanced", y=train_df["target_class"])

        model = XGBClassifier(**params)
        model.fit(
            train_df[feats], train_df["target_class"],
            sample_weight=weights,
            eval_set=[(test_df[feats], test_df["target_class"])],
            verbose=False,
        )

        proba = model.predict_proba(test_df[feats])
        scores.append(log_loss(test_df["target_class"], proba))

    return float(np.mean(scores))  # Minimize log loss


def tune_result_model(df: pd.DataFrame, n_trials: int = 80) -> dict:
    """Tune result model hyperparameters."""
    print("\n" + "=" * 60)
    print("🎯 RESULT MODEL — Optuna Tuning")
    print("=" * 60)

    feats = _filter_features(df, RESULT_FEATURES)

    study = optuna.create_study(direction="minimize", study_name="result_model")
    study.optimize(lambda trial: _result_objective(trial, df, feats), n_trials=n_trials)

    best = study.best_trial
    print(f"\n  Best Log Loss: {best.value:.4f}")
    print(f"  Best Params:   {json.dumps(best.params, indent=4)}")

    return best.params


# ═══════════════════════════════════════════════════════════
#  GOALS MODEL TUNING (HOME + AWAY)
# ═══════════════════════════════════════════════════════════

def _goals_objective(trial: optuna.Trial, df: pd.DataFrame, feats: list[str], target_col: str) -> float:
    """Walk-forward CV objective for goals model. Minimize MAE."""
    params = {
        "objective": "count:poisson",
        "n_estimators": trial.suggest_int("n_estimators", 500, 2500, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 15),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "early_stopping_rounds": 80,
        "random_state": 42,
        "verbosity": 0,
    }

    seasons = sorted(df["season_id"].unique())
    scores = []

    for i in range(MIN_TRAIN_SEASONS, len(seasons)):
        train_df = df[df["season_id"].isin(seasons[:i])]
        test_df = df[df["season_id"] == seasons[i]]
        if len(test_df) < 10:
            continue

        model = XGBRegressor(**params)
        model.fit(
            train_df[feats], train_df[target_col],
            eval_set=[(test_df[feats], test_df[target_col])],
            verbose=False,
        )

        pred = model.predict(test_df[feats])
        scores.append(mean_absolute_error(test_df[target_col], pred))

    return float(np.mean(scores))


def tune_goals_models(df: pd.DataFrame, n_trials: int = 60) -> tuple[dict, dict]:
    """Tune home and away goals models."""
    feats = _filter_features(df, GOALS_FEATURES)

    print("\n" + "=" * 60)
    print("🏠 HOME GOALS MODEL — Optuna Tuning")
    print("=" * 60)

    study_home = optuna.create_study(direction="minimize", study_name="home_goals")
    study_home.optimize(lambda t: _goals_objective(t, df, feats, "home_goals"), n_trials=n_trials)
    print(f"  Best MAE: {study_home.best_value:.4f}")
    print(f"  Best Params: {json.dumps(study_home.best_params, indent=4)}")

    print("\n" + "=" * 60)
    print("✈️  AWAY GOALS MODEL — Optuna Tuning")
    print("=" * 60)

    study_away = optuna.create_study(direction="minimize", study_name="away_goals")
    study_away.optimize(lambda t: _goals_objective(t, df, feats, "away_goals"), n_trials=n_trials)
    print(f"  Best MAE: {study_away.best_value:.4f}")
    print(f"  Best Params: {json.dumps(study_away.best_params, indent=4)}")

    return study_home.best_params, study_away.best_params


# ═══════════════════════════════════════════════════════════
#  OVER/UNDER 2.5 MODEL TUNING
# ═══════════════════════════════════════════════════════════

def _over25_objective(trial: optuna.Trial, df: pd.DataFrame, feats: list[str]) -> float:
    """Walk-forward CV objective for over/under model. Maximize AUC."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 500, 2500, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 3, 15),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.8, 1.5),
        "early_stopping_rounds": 80,
        "eval_metric": "logloss",
        "random_state": 42,
        "verbosity": 0,
    }

    seasons = sorted(df["season_id"].unique())
    scores = []

    for i in range(MIN_TRAIN_SEASONS, len(seasons)):
        train_df = df[df["season_id"].isin(seasons[:i])]
        test_df = df[df["season_id"] == seasons[i]]
        if len(test_df) < 10:
            continue

        model = XGBClassifier(**params)
        model.fit(
            train_df[feats], train_df["over25"],
            eval_set=[(test_df[feats], test_df["over25"])],
            verbose=False,
        )

        proba = model.predict_proba(test_df[feats])[:, 1]
        try:
            scores.append(roc_auc_score(test_df["over25"], proba))
        except ValueError:
            continue

    return -float(np.mean(scores))  # Negative because Optuna minimizes


def tune_over25_model(df: pd.DataFrame, n_trials: int = 60) -> dict:
    """Tune over/under 2.5 model."""
    print("\n" + "=" * 60)
    print("⚽ OVER/UNDER 2.5 MODEL — Optuna Tuning")
    print("=" * 60)

    # Over25 features: result features minus draw-rate features (keep pois_draw_prob)
    over_feats = [
        f for f in RESULT_FEATURES
        if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                     "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
    ]
    feats = _filter_features(df, over_feats)

    study = optuna.create_study(direction="minimize", study_name="over25")
    study.optimize(lambda t: _over25_objective(t, df, feats), n_trials=n_trials)
    print(f"  Best AUC: {-study.best_value:.4f}")
    print(f"  Best Params: {json.dumps(study.best_params, indent=4)}")

    return study.best_params


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

def main():
    print("OPTUNA HYPERPARAMETER TUNING")
    print("=" * 60)

    df = pd.read_parquet(DATASET)
    df["over25"] = (df["home_goals"] + df["away_goals"] > 2.5).astype(int)

    print(f"Dataset: {len(df)} satır")
    print(f"Sezonlar: {sorted(df['season_id'].unique())}")

    # Tune all models
    result_params = tune_result_model(df, n_trials=80)
    home_params, away_params = tune_goals_models(df, n_trials=60)
    over25_params = tune_over25_model(df, n_trials=60)

    # Save best hyperparameters
    best_all = {
        "result_model": result_params,
        "home_goals_model": home_params,
        "away_goals_model": away_params,
        "over25_model": over25_params,
    }

    BEST_PARAMS_PATH.parent.mkdir(exist_ok=True, parents=True)
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(best_all, f, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ Tüm best hyperparametreler kaydedildi: {BEST_PARAMS_PATH}")
    print("=" * 60)

    return best_all


if __name__ == "__main__":
    main()
