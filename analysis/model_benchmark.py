"""
LightGBM / CatBoost Benchmark — Phase 3 Step 4.

Aynı walk-forward CV yapısıyla XGBoost, LightGBM, CatBoost karşılaştırması.

Çalıştırma: python analysis/model_benchmark.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ─── Paths ───
DATASET = "data/final_training_dataset_2.parquet"
PARAMS_PATH = Path("models2/best_hyperparameters.json")
OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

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


def _create_models(framework: str, task: str, best_params: dict,
                   n_classes: int = 3, scale_pos_weight: float = 1.0):
    """
    Factory: create model instances for a given framework and task.
    task: 'result' | 'over25' | 'home_goals' | 'away_goals'
    """
    from xgboost import XGBClassifier, XGBRegressor

    if task == "result":
        rp = best_params.get("result_model", {})
        xgb_params = {
            "objective": "multi:softprob", "num_class": n_classes,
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
    elif task == "over25":
        op = best_params.get("over25_model", {})
        xgb_params = {
            "n_estimators": int(op.get("n_estimators", 1500)),
            "max_depth": int(op.get("max_depth", 4)),
            "learning_rate": float(op.get("learning_rate", 0.02)),
            "subsample": float(op.get("subsample", 0.8)),
            "colsample_bytree": float(op.get("colsample_bytree", 0.8)),
            "min_child_weight": int(op.get("min_child_weight", 5)),
            "reg_lambda": float(op.get("reg_lambda", 1.0)),
            "scale_pos_weight": scale_pos_weight,
            "early_stopping_rounds": 80,
            "eval_metric": "logloss",
            "random_state": 42, "verbosity": 0,
        }
    elif task in ("home_goals", "away_goals"):
        gp = best_params.get(f"{task}_model", {})
        xgb_params = {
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
    else:
        raise ValueError(f"Unknown task: {task}")

    if framework == "xgboost":
        if task in ("home_goals", "away_goals"):
            return XGBRegressor(**xgb_params)
        return XGBClassifier(**xgb_params)

    elif framework == "lightgbm":
        import lightgbm as lgb

        # Map XGBoost params to LightGBM
        lgb_params = {
            "n_estimators": xgb_params.get("n_estimators", 1000),
            "max_depth": xgb_params.get("max_depth", -1),
            "learning_rate": xgb_params.get("learning_rate", 0.02),
            "subsample": xgb_params.get("subsample", 0.8),
            "colsample_bytree": xgb_params.get("colsample_bytree", 0.8),
            "min_child_weight": xgb_params.get("min_child_weight", 5),
            "reg_lambda": xgb_params.get("reg_lambda", 1.0),
            "reg_alpha": xgb_params.get("reg_alpha", 0.0),
            "random_state": 42,
            "verbosity": -1,
            "n_jobs": -1,
        }

        if task == "result":
            lgb_params["objective"] = "multiclass"
            lgb_params["num_class"] = n_classes
            lgb_params["metric"] = "multi_logloss"
            return lgb.LGBMClassifier(**lgb_params)
        elif task == "over25":
            lgb_params["scale_pos_weight"] = scale_pos_weight
            lgb_params["metric"] = "binary_logloss"
            return lgb.LGBMClassifier(**lgb_params)
        else:
            lgb_params["objective"] = "poisson"
            return lgb.LGBMRegressor(**lgb_params)

    elif framework == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        cb_params = {
            "iterations": xgb_params.get("n_estimators", 1000),
            "depth": min(xgb_params.get("max_depth", 6), 10),
            "learning_rate": xgb_params.get("learning_rate", 0.02),
            "l2_leaf_reg": xgb_params.get("reg_lambda", 1.0),
            "random_seed": 42,
            "verbose": 0,
            "allow_writing_files": False,
            "early_stopping_rounds": 100,
        }

        if task == "result":
            cb_params["loss_function"] = "MultiClass"
            cb_params["classes_count"] = n_classes
            return CatBoostClassifier(**cb_params)
        elif task == "over25":
            cb_params["loss_function"] = "Logloss"
            cb_params["scale_pos_weight"] = scale_pos_weight
            return CatBoostClassifier(**cb_params)
        else:
            cb_params["loss_function"] = "Poisson"
            return CatBoostRegressor(**cb_params)


def _fit_model(model, framework: str, X_train, y_train, X_test, y_test,
               sample_weight=None):
    """Fit model with appropriate API for each framework."""
    if framework == "xgboost":
        fit_kwargs = {"eval_set": [(X_test, y_test)], "verbose": False}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(X_train, y_train, **fit_kwargs)

    elif framework == "lightgbm":
        callbacks = [
            __import__("lightgbm").early_stopping(80, verbose=False),
            __import__("lightgbm").log_evaluation(period=0),
        ]
        fit_kwargs = {
            "eval_set": [(X_test, y_test)],
            "callbacks": callbacks,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        model.fit(X_train, y_train, **fit_kwargs)

    elif framework == "catboost":
        from catboost import Pool
        train_pool = Pool(X_train, y_train, weight=sample_weight)
        eval_pool = Pool(X_test, y_test)
        model.fit(train_pool, eval_set=eval_pool, verbose=False)

    return model


def benchmark_result_model(df, feats, best_params):
    """Walk-forward CV benchmark for result model across all frameworks."""
    print("\n" + "=" * 60)
    print("🏆 RESULT MODEL — Framework Benchmark")
    print("=" * 60)

    seasons = sorted(df["season_id"].unique())
    frameworks = ["xgboost", "lightgbm", "catboost"]
    all_results = {fw: [] for fw in frameworks}

    for i in range(5, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]
        if len(test_df) < 10:
            continue

        X_train, y_train = train_df[feats], train_df["target_class"]
        X_test, y_test = test_df[feats], test_df["target_class"]
        weights = compute_sample_weight(class_weight="balanced", y=y_train)

        for fw in frameworks:
            try:
                model = _create_models(fw, "result", best_params)
                model = _fit_model(model, fw, X_train, y_train, X_test, y_test, weights)

                proba = model.predict_proba(X_test)
                preds = proba.argmax(axis=1) if isinstance(proba, np.ndarray) else np.array(proba).argmax(axis=1)

                all_results[fw].append({
                    "season": int(test_season),
                    "accuracy": accuracy_score(y_test, preds),
                    "log_loss": log_loss(y_test, proba),
                    "f1": f1_score(y_test, preds, average="weighted"),
                })
            except Exception as e:
                print(f"  [!] {fw} failed season {test_season}: {e}")
                all_results[fw].append({
                    "season": int(test_season),
                    "accuracy": 0, "log_loss": 2.0, "f1": 0,
                })

        acc_str = " | ".join(
            f"{fw[:3]}={all_results[fw][-1]['accuracy']:.3f}"
            for fw in frameworks
        )
        print(f"  Season {test_season}: {acc_str}")

    return all_results


def benchmark_over25_model(df, feats, best_params):
    """Walk-forward CV benchmark for over25 model."""
    print("\n" + "=" * 60)
    print("⚽ OVER/UNDER 2.5 — Framework Benchmark")
    print("=" * 60)

    df["over25"] = (df["home_goals"] + df["away_goals"] > 2.5).astype(int)
    seasons = sorted(df["season_id"].unique())
    frameworks = ["xgboost", "lightgbm", "catboost"]
    all_results = {fw: [] for fw in frameworks}

    for i in range(5, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]

        train_df = df[df["season_id"].isin(train_seasons)]
        test_df = df[df["season_id"] == test_season]
        if len(test_df) < 10:
            continue

        X_train, y_train = train_df[feats], train_df["over25"]
        X_test, y_test = test_df[feats], test_df["over25"]
        ratio = float(np.sum(y_train == 0)) / max(np.sum(y_train == 1), 1)

        for fw in frameworks:
            try:
                model = _create_models(fw, "over25", best_params, scale_pos_weight=ratio)
                model = _fit_model(model, fw, X_train, y_train, X_test, y_test)

                proba = model.predict_proba(X_test)
                if isinstance(proba, np.ndarray):
                    proba_pos = proba[:, 1]
                else:
                    proba_pos = np.array(proba)[:, 1]
                preds = (proba_pos > 0.5).astype(int)

                all_results[fw].append({
                    "season": int(test_season),
                    "accuracy": accuracy_score(y_test, preds),
                    "auc": roc_auc_score(y_test, proba_pos),
                })
            except Exception as e:
                print(f"  [!] {fw} failed season {test_season}: {e}")
                all_results[fw].append({
                    "season": int(test_season),
                    "accuracy": 0, "auc": 0.5,
                })

        auc_str = " | ".join(
            f"{fw[:3]}={all_results[fw][-1]['auc']:.3f}"
            for fw in frameworks
        )
        print(f"  Season {test_season}: {auc_str}")

    return all_results


def benchmark_goals_model(df, feats, best_params):
    """Walk-forward CV benchmark for goals models."""
    print("\n" + "=" * 60)
    print("🥅 GOALS MODELS — Framework Benchmark")
    print("=" * 60)

    seasons = sorted(df["season_id"].unique())
    frameworks = ["xgboost", "lightgbm", "catboost"]

    goals_results = {}

    for target_col, task_name in [("home_goals", "home_goals"), ("away_goals", "away_goals")]:
        print(f"\n  --- {target_col.upper()} ---")
        all_results = {fw: [] for fw in frameworks}

        for i in range(5, len(seasons)):
            train_seasons = seasons[:i]
            test_season = seasons[i]

            train_df = df[df["season_id"].isin(train_seasons)]
            test_df = df[df["season_id"] == test_season]
            if len(test_df) < 10:
                continue

            for fw in frameworks:
                try:
                    model = _create_models(fw, task_name, best_params)
                    model = _fit_model(
                        model, fw,
                        train_df[feats], train_df[target_col],
                        test_df[feats], test_df[target_col]
                    )

                    pred = model.predict(test_df[feats])
                    mae = mean_absolute_error(test_df[target_col], pred)
                    all_results[fw].append({
                        "season": int(test_season), "mae": mae,
                    })
                except Exception as e:
                    print(f"    [!] {fw} failed season {test_season}: {e}")
                    all_results[fw].append({"season": int(test_season), "mae": 2.0})

            mae_str = " | ".join(
                f"{fw[:3]}={all_results[fw][-1]['mae']:.4f}"
                for fw in frameworks
            )
            print(f"    Season {test_season}: {mae_str}")

        goals_results[target_col] = all_results

    return goals_results


def print_benchmark_table(all_results: dict, model_name: str, metrics: list[str]):
    """Print comparison table."""
    print(f"\n{'=' * 60}")
    print(f"📊 {model_name} — BENCHMARK SUMMARY")
    print("=" * 60)

    header = f"{'Framework':<12}"
    for m in metrics:
        header += f"  {m:>12s}  {'±std':>8s}"
    print(header)
    print("-" * len(header))

    best = {m: (None, None) for m in metrics}

    for fw, results in all_results.items():
        df = pd.DataFrame(results)
        row = f"{fw:<12}"
        for m in metrics:
            mean_val = df[m].mean()
            std_val = df[m].std()
            row += f"  {mean_val:>12.4f}  {std_val:>8.4f}"

            is_lower_better = m in ("log_loss", "mae")
            if best[m][0] is None:
                best[m] = (fw, mean_val)
            elif is_lower_better and mean_val < best[m][1]:
                best[m] = (fw, mean_val)
            elif not is_lower_better and mean_val > best[m][1]:
                best[m] = (fw, mean_val)
        print(row)

    print(f"\n  🏆 Best per metric:")
    for m, (fw, val) in best.items():
        print(f"    {m}: {fw} ({val:.4f})")

    return best


def main():
    print("=" * 60)
    print("MODEL FRAMEWORK BENCHMARK — Phase 3")
    print("XGBoost vs LightGBM vs CatBoost")
    print("=" * 60)

    df = pd.read_parquet(DATASET)
    best_params = _load_best_params()

    result_feats = [f for f in RESULT_FEATURES if f in df.columns]
    goals_feats = [f for f in GOALS_FEATURES if f in df.columns]
    over_feats = [f for f in OVER_FEATURES if f in df.columns]

    # ─── 1. Result Model Benchmark ───
    result_results = benchmark_result_model(df, result_feats, best_params)
    result_best = print_benchmark_table(
        result_results, "RESULT MODEL", ["accuracy", "log_loss", "f1"]
    )

    # ─── 2. Over25 Model Benchmark ───
    over_results = benchmark_over25_model(df.copy(), over_feats, best_params)
    over_best = print_benchmark_table(
        over_results, "OVER/UNDER 2.5", ["accuracy", "auc"]
    )

    # ─── 3. Goals Models Benchmark ───
    goals_results = benchmark_goals_model(df, goals_feats, best_params)

    for target, results_dict in goals_results.items():
        target_best = print_benchmark_table(
            results_dict, f"{target.upper()} MODEL", ["mae"]
        )

    # ─── Save all results ───
    benchmark_report = {}
    for name, results in [("result", result_results), ("over25", over_results)]:
        benchmark_report[name] = {}
        for fw, r_list in results.items():
            df_r = pd.DataFrame(r_list)
            benchmark_report[name][fw] = {
                col: {"mean": float(df_r[col].mean()), "std": float(df_r[col].std())}
                for col in df_r.columns if col != "season"
            }

    for target, results_dict in goals_results.items():
        benchmark_report[target] = {}
        for fw, r_list in results_dict.items():
            df_r = pd.DataFrame(r_list)
            benchmark_report[target][fw] = {
                "mae": {"mean": float(df_r["mae"].mean()), "std": float(df_r["mae"].std())}
            }

    report_path = OUTPUT_DIR / "model_benchmark.json"
    with open(report_path, "w") as f:
        json.dump(benchmark_report, f, indent=2)

    print(f"\n📄 Benchmark report: {report_path}")

    # ─── Final Recommendation ───
    print(f"\n{'=' * 60}")
    print("💡 FINAL RECOMMENDATION")
    print("=" * 60)

    for model_name, best_dict in [("Result", result_best), ("Over25", over_best)]:
        primary = list(best_dict.values())[0]
        print(f"  {model_name}: {primary[0]} ({list(best_dict.keys())[0]}={primary[1]:.4f})")


if __name__ == "__main__":
    main()
