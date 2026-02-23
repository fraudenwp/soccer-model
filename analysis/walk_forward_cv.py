"""
Sezon bazlı Walk-Forward Cross Validation.
Her fold'da önceki sezonlarla eğitip sonraki sezonla test eder.
Çalıştırma: python analysis/walk_forward_cv.py
"""
import json
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, log_loss, f1_score,
    mean_absolute_error, roc_auc_score
)
from pathlib import Path

DATASET = "data/final_training_dataset_2.parquet"
PARAMS_PATH = Path("models2/best_hyperparameters.json")
PRUNED_PATH = Path("models2/pruned_features.json")


def _load_best_params() -> dict:
    """Load Optuna-tuned hyperparameters if available."""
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

# Varsayılan parametreler (Optuna ile override edilir)
_DEFAULT_RESULT_PARAMS = {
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
    "eval_metric": "mlogloss",
    "random_state": 42,
    "verbosity": 0,
}

OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def walk_forward_result():
    df = pd.read_parquet(DATASET)

    # Use pruned features if available
    pruned = _load_pruned_features()
    if pruned:
        candidate_feats = pruned["result_features"]
        print(f"  📌 Pruned result features: {len(candidate_feats)}")
    else:
        candidate_feats = RESULT_FEATURES

    feats = [f for f in candidate_feats if f in df.columns]
    missing = set(RESULT_FEATURES) - set(feats)
    if missing:
        print(f"  [~] Eksik feature'lar atlanıyor: {missing}")

    # Optuna parametrelerini yükle
    best_params = _load_best_params()
    RESULT_PARAMS = {**_DEFAULT_RESULT_PARAMS}
    if "result_model" in best_params:
        optuna_p = best_params["result_model"]
        for k, v in optuna_p.items():
            if k in ("n_estimators", "max_depth", "min_child_weight"):
                RESULT_PARAMS[k] = int(v)
            else:
                RESULT_PARAMS[k] = float(v)
        print(f"  → Optuna result params uygulandı")

    seasons = sorted(df["season_id"].unique())
    print(f"Toplam {len(seasons)} sezon: {seasons}")

    min_train_seasons = 5
    results = []

    for i in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]

        if len(test_df) < 10:
            continue

        X_train = train_df[feats]
        y_train = train_df["target_class"]
        X_test = test_df[feats]
        y_test = test_df["target_class"]

        weights = compute_sample_weight(class_weight="balanced", y=y_train)

        model = XGBClassifier(**RESULT_PARAMS)
        model.fit(
            X_train, y_train,
            sample_weight=weights,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        proba = model.predict_proba(X_test)
        preds = proba.argmax(axis=1)

        acc = accuracy_score(y_test, preds)
        ll = log_loss(y_test, proba)
        f1 = f1_score(y_test, preds, average="weighted")

        result = {
            "test_season": int(test_season),
            "train_seasons": len(train_seasons),
            "train_matches": len(train_df),
            "test_matches": len(test_df),
            "accuracy": acc,
            "log_loss": ll,
            "weighted_f1": f1,
        }
        results.append(result)

        print(
            f"  Season {test_season}: "
            f"Acc={acc:.3f} | LL={ll:.4f} | F1={f1:.3f} | "
            f"Train={len(train_df)} | Test={len(test_df)}"
        )

    df_results = pd.DataFrame(results)

    print(f"\n{'='*60}")
    print("WALK-FORWARD CV - RESULT MODEL ÖZET")
    print("=" * 60)
    print(f"  Fold sayısı:   {len(df_results)}")
    print(f"  Accuracy:      {df_results['accuracy'].mean():.4f} +/- {df_results['accuracy'].std():.4f}")
    print(f"  Log Loss:      {df_results['log_loss'].mean():.4f} +/- {df_results['log_loss'].std():.4f}")
    print(f"  Weighted F1:   {df_results['weighted_f1'].mean():.4f} +/- {df_results['weighted_f1'].std():.4f}")
    print(f"  Min Accuracy:  {df_results['accuracy'].min():.4f}")
    print(f"  Max Accuracy:  {df_results['accuracy'].max():.4f}")

    df_results.to_csv(OUTPUT_DIR / "walk_forward_result.csv", index=False)
    print(f"\nSonuçlar: {OUTPUT_DIR / 'walk_forward_result.csv'}")
    return df_results


def walk_forward_over25():
    """Over/Under modeli için walk-forward CV."""
    df = pd.read_parquet(DATASET)

    # Use pruned features if available
    pruned = _load_pruned_features()
    if pruned:
        candidate_feats = pruned["over_features"]
        print(f"  📌 Pruned over features: {len(candidate_feats)}")
    else:
        candidate_feats = RESULT_FEATURES

    feats = [f for f in candidate_feats if f in df.columns]

    df["over25"] = (df["home_goals"] + df["away_goals"] > 2.5).astype(int)
    seasons = sorted(df["season_id"].unique())

    min_train_seasons = 5
    results = []

    for i in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]

        if len(test_df) < 10:
            continue

        X_train = train_df[feats]
        y_train = train_df["over25"]
        X_test = test_df[feats]
        y_test = test_df["over25"]

        ratio = float(np.sum(y_train == 0)) / max(np.sum(y_train == 1), 1)

        # Over25 Optuna parametreleri
        best_params = _load_best_params() if i == min_train_seasons else best_params
        over_p = best_params.get("over25_model", {})
        over_params = {
            "n_estimators": int(over_p.get("n_estimators", 1500)),
            "max_depth": int(over_p.get("max_depth", 4)),
            "learning_rate": float(over_p.get("learning_rate", 0.02)),
            "subsample": float(over_p.get("subsample", 0.8)),
            "colsample_bytree": float(over_p.get("colsample_bytree", 0.8)),
            "min_child_weight": int(over_p.get("min_child_weight", 5)),
            "reg_lambda": float(over_p.get("reg_lambda", 1.0)),
            "scale_pos_weight": float(over_p.get("scale_pos_weight", ratio)),
            "early_stopping_rounds": 80,
            "eval_metric": "logloss",
            "random_state": 42,
            "verbosity": 0,
        }

        model = XGBClassifier(**over_params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        proba = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, proba)

        results.append({
            "test_season": int(test_season),
            "test_matches": len(test_df),
            "accuracy": acc,
            "roc_auc": auc,
        })
        print(f"  Season {test_season}: Acc={acc:.3f} | AUC={auc:.3f}")

    df_results = pd.DataFrame(results)
    print(f"\nWALK-FORWARD CV - OVER/UNDER ÖZET")
    print(f"  Accuracy: {df_results['accuracy'].mean():.4f} +/- {df_results['accuracy'].std():.4f}")
    print(f"  ROC AUC:  {df_results['roc_auc'].mean():.4f} +/- {df_results['roc_auc'].std():.4f}")

    df_results.to_csv(OUTPUT_DIR / "walk_forward_over25.csv", index=False)
    return df_results


def walk_forward_goals():
    """Gol modelleri için walk-forward CV."""
    df = pd.read_parquet(DATASET)

    # Use pruned features if available
    pruned = _load_pruned_features()
    if pruned:
        goals_feats_candidate = pruned["goals_features"]
        print(f"  📌 Pruned goals features: {len(goals_feats_candidate)}")
    else:
        goals_feats_candidate = [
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
    feats = [f for f in goals_feats_candidate if f in df.columns]
    seasons = sorted(df["season_id"].unique())

    for target_col, label in [("home_goals", "HOME"), ("away_goals", "AWAY")]:
        print(f"\n{'='*60}")
        print(f"{label} GOALS - Walk-Forward CV")
        print("=" * 60)

        min_train_seasons = 5
        results = []

        for i in range(min_train_seasons, len(seasons)):
            train_seasons = seasons[:i]
            test_season = seasons[i]

            train_df = df[df["season_id"].isin(train_seasons)]
            test_df = df[df["season_id"] == test_season]

            if len(test_df) < 10:
                continue

            # Goals Optuna parametreleri
            goals_key = "home_goals_model" if target_col == "home_goals" else "away_goals_model"
            best_params = _load_best_params() if (i == min_train_seasons and target_col == "home_goals") else best_params
            gp = best_params.get(goals_key, {})
            goals_params = {
                "objective": "count:poisson",
                "n_estimators": int(gp.get("n_estimators", 1500)),
                "max_depth": int(gp.get("max_depth", 4)),
                "learning_rate": float(gp.get("learning_rate", 0.02)),
                "subsample": float(gp.get("subsample", 0.8)),
                "colsample_bytree": float(gp.get("colsample_bytree", 0.8)),
                "min_child_weight": int(gp.get("min_child_weight", 5)),
                "reg_lambda": float(gp.get("reg_lambda", 1.0)),
                "early_stopping_rounds": 80,
                "random_state": 42,
                "verbosity": 0,
            }

            model = XGBRegressor(**goals_params)
            model.fit(
                train_df[feats], train_df[target_col],
                eval_set=[(test_df[feats], test_df[target_col])],
                verbose=False,
            )

            pred = model.predict(test_df[feats])
            mae = mean_absolute_error(test_df[target_col], pred)

            results.append({
                "test_season": int(test_season),
                "test_matches": len(test_df),
                "mae": mae,
            })
            print(f"  Season {test_season}: MAE={mae:.4f}")

        df_results = pd.DataFrame(results)
        print(f"\n  Ortalama MAE: {df_results['mae'].mean():.4f} +/- {df_results['mae'].std():.4f}")
        df_results.to_csv(OUTPUT_DIR / f"walk_forward_{target_col}.csv", index=False)


if __name__ == "__main__":
    print("WALK-FORWARD CROSS VALIDATION")
    print("=" * 60)

    walk_forward_result()
    walk_forward_over25()
    walk_forward_goals()

    print(f"\nTüm CV sonuçları analysis/results/ altında")
