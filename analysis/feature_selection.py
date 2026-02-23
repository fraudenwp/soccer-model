"""
Feature Selection / Pruning — Phase 3 Step 1.

Permutation Importance + Recursive Feature Elimination ile
düşük değerli feature'ları tespit eder, pruned listeleri kaydeder.

Çalıştırma: python analysis/feature_selection.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ─── Paths ───
DATASET = "data/final_training_dataset_2.parquet"
PARAMS_PATH = Path("models2/best_hyperparameters.json")
OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# ─── Feature lists (same as train_ensemble.py) ───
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
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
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
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    "home_days_rest", "away_days_rest", "rest_diff",
]

OVER_FEATURES = [
    f for f in RESULT_FEATURES
    if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                 "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
]


def _load_best_params() -> dict:
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH) as f:
            return json.load(f)
    return {}


def _permutation_importance_result(df, feats, best_params):
    """Permutation importance for result model via walk-forward."""
    print("\n" + "=" * 60)
    print("📊 RESULT MODEL — Permutation Importance")
    print("=" * 60)

    seasons = sorted(df["season_id"].unique())
    min_train = 5

    # Use last 5 folds for importance calculation
    importance_scores = {f: [] for f in feats}

    for i in range(max(min_train, len(seasons) - 5), len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]
        if len(test_df) < 10:
            continue

        X_train, y_train = train_df[feats], train_df["target_class"]
        X_test, y_test = test_df[feats], test_df["target_class"]
        weights = compute_sample_weight(class_weight="balanced", y=y_train)

        rp = best_params.get("result_model", {})
        params = {
            "objective": "multi:softprob", "num_class": 3,
            "n_estimators": int(rp.get("n_estimators", 800)),
            "max_depth": int(rp.get("max_depth", 5)),
            "learning_rate": float(rp.get("learning_rate", 0.02)),
            "gamma": float(rp.get("gamma", 0.3)),
            "min_child_weight": int(rp.get("min_child_weight", 5)),
            "subsample": float(rp.get("subsample", 0.75)),
            "colsample_bytree": float(rp.get("colsample_bytree", 0.7)),
            "reg_alpha": float(rp.get("reg_alpha", 0.05)),
            "reg_lambda": float(rp.get("reg_lambda", 2.0)),
            "early_stopping_rounds": 100,
            "eval_metric": "mlogloss",
            "random_state": 42, "verbosity": 0,
        }

        model = XGBClassifier(**params)
        model.fit(X_train, y_train, sample_weight=weights,
                  eval_set=[(X_test, y_test)], verbose=False)

        perm = permutation_importance(
            model, X_test, y_test,
            scoring="accuracy", n_repeats=10, random_state=42, n_jobs=-1
        )
        for j, f in enumerate(feats):
            importance_scores[f].append(perm.importances_mean[j])

        print(f"  Season {test_season}: done")

    # Average across folds
    imp_df = pd.DataFrame({
        "feature": feats,
        "mean_importance": [np.mean(importance_scores[f]) for f in feats],
        "std_importance": [np.std(importance_scores[f]) for f in feats],
    }).sort_values("mean_importance", ascending=False)

    return imp_df


def _permutation_importance_goals(df, feats, best_params, target_col, label):
    """Permutation importance for a goals model."""
    print(f"\n{'=' * 60}")
    print(f"📊 {label} GOALS — Permutation Importance")
    print("=" * 60)

    seasons = sorted(df["season_id"].unique())
    importance_scores = {f: [] for f in feats}

    goals_key = "home_goals_model" if target_col == "home_goals" else "away_goals_model"
    gp = best_params.get(goals_key, {})
    params = {
        "objective": "count:poisson",
        "n_estimators": int(gp.get("n_estimators", 1500)),
        "max_depth": int(gp.get("max_depth", 4)),
        "learning_rate": float(gp.get("learning_rate", 0.02)),
        "subsample": float(gp.get("subsample", 0.8)),
        "colsample_bytree": float(gp.get("colsample_bytree", 0.8)),
        "min_child_weight": int(gp.get("min_child_weight", 5)),
        "reg_lambda": float(gp.get("reg_lambda", 1.0)),
        "early_stopping_rounds": 80,
        "random_state": 42, "verbosity": 0,
    }

    for i in range(max(5, len(seasons) - 5), len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]
        if len(test_df) < 10:
            continue

        model = XGBRegressor(**params)
        model.fit(train_df[feats], train_df[target_col],
                  eval_set=[(test_df[feats], test_df[target_col])],
                  verbose=False)

        perm = permutation_importance(
            model, test_df[feats], test_df[target_col],
            scoring="neg_mean_absolute_error", n_repeats=10,
            random_state=42, n_jobs=-1
        )
        for j, f in enumerate(feats):
            importance_scores[f].append(perm.importances_mean[j])

        print(f"  Season {test_season}: done")

    imp_df = pd.DataFrame({
        "feature": feats,
        "mean_importance": [np.mean(importance_scores[f]) for f in feats],
        "std_importance": [np.std(importance_scores[f]) for f in feats],
    }).sort_values("mean_importance", ascending=False)

    return imp_df


def _permutation_importance_over25(df, feats, best_params):
    """Permutation importance for over25 model."""
    print(f"\n{'=' * 60}")
    print(f"📊 OVER/UNDER 2.5 — Permutation Importance")
    print("=" * 60)

    df["over25"] = (df["home_goals"] + df["away_goals"] > 2.5).astype(int)
    seasons = sorted(df["season_id"].unique())
    importance_scores = {f: [] for f in feats}

    op = best_params.get("over25_model", {})
    params = {
        "n_estimators": int(op.get("n_estimators", 1500)),
        "max_depth": int(op.get("max_depth", 4)),
        "learning_rate": float(op.get("learning_rate", 0.02)),
        "subsample": float(op.get("subsample", 0.8)),
        "colsample_bytree": float(op.get("colsample_bytree", 0.8)),
        "min_child_weight": int(op.get("min_child_weight", 5)),
        "reg_lambda": float(op.get("reg_lambda", 1.0)),
        "scale_pos_weight": float(op.get("scale_pos_weight", 1.0)),
        "early_stopping_rounds": 80,
        "eval_metric": "logloss",
        "random_state": 42, "verbosity": 0,
    }

    for i in range(max(5, len(seasons) - 5), len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]
        if len(test_df) < 10:
            continue

        model = XGBClassifier(**params)
        model.fit(train_df[feats], train_df["over25"],
                  eval_set=[(test_df[feats], test_df["over25"])],
                  verbose=False)

        perm = permutation_importance(
            model, test_df[feats], test_df["over25"],
            scoring="roc_auc", n_repeats=10,
            random_state=42, n_jobs=-1
        )
        for j, f in enumerate(feats):
            importance_scores[f].append(perm.importances_mean[j])

        print(f"  Season {test_season}: done")

    imp_df = pd.DataFrame({
        "feature": feats,
        "mean_importance": [np.mean(importance_scores[f]) for f in feats],
        "std_importance": [np.std(importance_scores[f]) for f in feats],
    }).sort_values("mean_importance", ascending=False)

    return imp_df


def select_features(imp_df: pd.DataFrame, model_name: str,
                    threshold: float = 0.0) -> list[str]:
    """
    Select features with positive permutation importance.
    Features with importance <= threshold are pruned.
    """
    selected = imp_df[imp_df["mean_importance"] > threshold]["feature"].tolist()
    pruned = imp_df[imp_df["mean_importance"] <= threshold]["feature"].tolist()

    print(f"\n  {model_name}: {len(selected)} selected, {len(pruned)} pruned")
    if pruned:
        print(f"  Pruned: {pruned}")

    return selected


def main():
    print("=" * 60)
    print("FEATURE SELECTION / PRUNING — Phase 3")
    print("=" * 60)

    df = pd.read_parquet(DATASET)
    best_params = _load_best_params()

    # Filter to available features
    result_feats = [f for f in RESULT_FEATURES if f in df.columns]
    goals_feats = [f for f in GOALS_FEATURES if f in df.columns]
    over_feats = [f for f in OVER_FEATURES if f in df.columns]

    # ─── Permutation Importance for all models ───
    result_imp = _permutation_importance_result(df, result_feats, best_params)
    home_imp = _permutation_importance_goals(df, goals_feats, best_params, "home_goals", "HOME")
    away_imp = _permutation_importance_goals(df, goals_feats, best_params, "away_goals", "AWAY")
    over_imp = _permutation_importance_over25(df.copy(), over_feats, best_params)

    # ─── Save detailed results ───
    all_importance = pd.concat([
        result_imp.assign(model="result"),
        home_imp.assign(model="home_goals"),
        away_imp.assign(model="away_goals"),
        over_imp.assign(model="over25"),
    ])
    all_importance.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)
    print(f"\n📄 Detaylı sonuçlar: {OUTPUT_DIR / 'permutation_importance.csv'}")

    # ─── Select features (threshold = 0: remove noise features) ───
    print("\n" + "=" * 60)
    print("🔪 FEATURE PRUNING RESULTS")
    print("=" * 60)

    result_selected = select_features(result_imp, "Result")
    goals_selected = select_features(
        # Union of home + away goals importances
        pd.DataFrame({
            "feature": goals_feats,
            "mean_importance": [
                max(
                    home_imp[home_imp["feature"] == f]["mean_importance"].values[0],
                    away_imp[away_imp["feature"] == f]["mean_importance"].values[0]
                ) if f in home_imp["feature"].values and f in away_imp["feature"].values
                else 0.0
                for f in goals_feats
            ],
        }),
        "Goals (union)",
    )
    over_selected = select_features(over_imp, "Over25")

    # Over features = over_selected intersected with OVER_FEATURES
    over_selected = [f for f in over_selected if f in OVER_FEATURES]

    # ─── Save pruned feature lists ───
    pruned_config = {
        "result_features": result_selected,
        "goals_features": goals_selected,
        "over_features": over_selected,
        "meta_features": ["pred_home_goals", "pred_away_goals", "pred_total_goals"],
        "pruning_threshold": 0.0,
        "original_counts": {
            "result": len(result_feats),
            "goals": len(goals_feats),
            "over": len(over_feats),
        },
        "pruned_counts": {
            "result": len(result_selected),
            "goals": len(goals_selected),
            "over": len(over_selected),
        },
    }

    config_path = Path("models2/pruned_features.json")
    with open(config_path, "w") as f:
        json.dump(pruned_config, f, indent=2)

    print(f"\n📄 Pruned feature config: {config_path}")

    # ─── Print top features per model ───
    for name, imp_df in [("Result", result_imp), ("Home Goals", home_imp),
                         ("Away Goals", away_imp), ("Over25", over_imp)]:
        print(f"\n--- {name} — Top 15 Permutation Importance ---")
        top15 = imp_df.head(15)
        for _, row in top15.iterrows():
            marker = "✅" if row["mean_importance"] > 0 else "❌"
            print(f"  {marker} {row['feature']:35s} {row['mean_importance']:+.5f} ± {row['std_importance']:.5f}")

    # ─── Summary ───
    print(f"\n{'=' * 60}")
    print("📋 FEATURE SELECTION SUMMARY")
    print("=" * 60)
    print(f"  Result:  {len(result_feats)} → {len(result_selected)} features")
    print(f"  Goals:   {len(goals_feats)} → {len(goals_selected)} features")
    print(f"  Over25:  {len(over_feats)} → {len(over_selected)} features")
    print(f"\n  Config: {config_path}")


if __name__ == "__main__":
    main()
