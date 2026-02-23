"""
Probability Calibration — Phase 3 Step 2.

Platt Scaling (sigmoid) ve Isotonic Regression ile
model olasılıklarını kalibre eder. Walk-forward CV ile
kalibrasyon öncesi vs sonrası karşılaştırma yapar.

Çalıştırma: python analysis/calibration_analysis.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ─── Paths ───
DATASET = "data/final_training_dataset_2.parquet"
PARAMS_PATH = Path("models2/best_hyperparameters.json")
OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Feature lists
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

OVER_FEATURES = [
    f for f in RESULT_FEATURES
    if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                 "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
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

META_FEATURES = ["pred_home_goals", "pred_away_goals", "pred_total_goals"]


def _load_best_params() -> dict:
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH) as f:
            return json.load(f)
    return {}


def _brier_multi(y_true_onehot, y_proba):
    """Brier score for multi-class (lower = better)."""
    return np.mean(np.sum((y_proba - y_true_onehot) ** 2, axis=1))


def calibration_result_walkforward():
    """Walk-forward comparison: uncalibrated vs Platt vs Isotonic for result model."""
    print("\n" + "=" * 60)
    print("🎯 RESULT MODEL — Calibration Analysis")
    print("=" * 60)

    df = pd.read_parquet(DATASET)
    best_params = _load_best_params()
    feats = [f for f in RESULT_FEATURES if f in df.columns]
    seasons = sorted(df["season_id"].unique())
    min_train = 5

    results = {"uncalibrated": [], "platt": [], "isotonic": []}

    for i in range(min_train, len(seasons)):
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

        # 1. Uncalibrated XGBoost
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, sample_weight=weights,
                  eval_set=[(X_test, y_test)], verbose=False)
        uncal_proba = model.predict_proba(X_test)

        # One-hot encode y_test for Brier score
        y_onehot = np.zeros((len(y_test), 3))
        for j, label in enumerate(y_test):
            y_onehot[j, label] = 1

        uncal_ll = log_loss(y_test, uncal_proba)
        uncal_brier = _brier_multi(y_onehot, uncal_proba)
        uncal_acc = accuracy_score(y_test, uncal_proba.argmax(axis=1))

        results["uncalibrated"].append({
            "season": int(test_season),
            "accuracy": uncal_acc,
            "log_loss": uncal_ll,
            "brier": uncal_brier,
        })

        # 2. Platt Scaling (sigmoid) — separate model without early_stopping
        try:
            cal_params = {k: v for k, v in params.items()
                          if k not in ("early_stopping_rounds", "eval_metric")}
            cal_model_p = XGBClassifier(**cal_params)
            cal_platt = CalibratedClassifierCV(cal_model_p, method="sigmoid", cv=3)
            cal_platt.fit(X_train, y_train, sample_weight=weights)
            platt_proba = cal_platt.predict_proba(X_test)

            results["platt"].append({
                "season": int(test_season),
                "accuracy": accuracy_score(y_test, platt_proba.argmax(axis=1)),
                "log_loss": log_loss(y_test, platt_proba),
                "brier": _brier_multi(y_onehot, platt_proba),
            })
        except Exception as e:
            print(f"  [!] Platt failed season {test_season}: {e}")
            results["platt"].append(results["uncalibrated"][-1].copy())

        # 3. Isotonic Regression
        try:
            cal_params = {k: v for k, v in params.items()
                          if k not in ("early_stopping_rounds", "eval_metric")}
            cal_model_i = XGBClassifier(**cal_params)
            cal_iso = CalibratedClassifierCV(cal_model_i, method="isotonic", cv=3)
            cal_iso.fit(X_train, y_train, sample_weight=weights)
            iso_proba = cal_iso.predict_proba(X_test)

            results["isotonic"].append({
                "season": int(test_season),
                "accuracy": accuracy_score(y_test, iso_proba.argmax(axis=1)),
                "log_loss": log_loss(y_test, iso_proba),
                "brier": _brier_multi(y_onehot, iso_proba),
            })
        except Exception as e:
            print(f"  [!] Isotonic failed season {test_season}: {e}")
            results["isotonic"].append(results["uncalibrated"][-1].copy())

        print(
            f"  Season {test_season}: "
            f"Uncal LL={uncal_ll:.4f} | Platt LL={results['platt'][-1]['log_loss']:.4f} | "
            f"Iso LL={results['isotonic'][-1]['log_loss']:.4f}"
        )

    return results


def calibration_over25_walkforward():
    """Walk-forward comparison for over 2.5 model."""
    print("\n" + "=" * 60)
    print("⚽ OVER/UNDER 2.5 — Calibration Analysis")
    print("=" * 60)

    df = pd.read_parquet(DATASET)
    best_params = _load_best_params()
    feats = [f for f in OVER_FEATURES if f in df.columns]
    df["over25"] = (df["home_goals"] + df["away_goals"] > 2.5).astype(int)
    seasons = sorted(df["season_id"].unique())

    results = {"uncalibrated": [], "platt": [], "isotonic": []}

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
        op = best_params.get("over25_model", {})
        params = {
            "n_estimators": int(op.get("n_estimators", 1500)),
            "max_depth": int(op.get("max_depth", 4)),
            "learning_rate": float(op.get("learning_rate", 0.02)),
            "subsample": float(op.get("subsample", 0.8)),
            "colsample_bytree": float(op.get("colsample_bytree", 0.8)),
            "min_child_weight": int(op.get("min_child_weight", 5)),
            "reg_lambda": float(op.get("reg_lambda", 1.0)),
            "scale_pos_weight": float(op.get("scale_pos_weight", ratio)),
            "early_stopping_rounds": 80,
            "eval_metric": "logloss",
            "random_state": 42, "verbosity": 0,
        }

        # Uncalibrated
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        uncal_proba = model.predict_proba(X_test)[:, 1]

        uncal_ll = log_loss(y_test, uncal_proba)
        uncal_brier = brier_score_loss(y_test, uncal_proba)
        uncal_auc = roc_auc_score(y_test, uncal_proba)

        results["uncalibrated"].append({
            "season": int(test_season), "auc": uncal_auc,
            "log_loss": uncal_ll, "brier": uncal_brier,
        })

        # Platt
        try:
            cal_params = {k: v for k, v in params.items()
                          if k not in ("early_stopping_rounds", "eval_metric")}
            cal_model_p = XGBClassifier(**cal_params)
            cal_platt = CalibratedClassifierCV(cal_model_p, method="sigmoid", cv=3)
            cal_platt.fit(X_train, y_train)
            platt_proba = cal_platt.predict_proba(X_test)[:, 1]
            results["platt"].append({
                "season": int(test_season),
                "auc": roc_auc_score(y_test, platt_proba),
                "log_loss": log_loss(y_test, platt_proba),
                "brier": brier_score_loss(y_test, platt_proba),
            })
        except Exception:
            results["platt"].append(results["uncalibrated"][-1].copy())

        # Isotonic
        try:
            cal_params = {k: v for k, v in params.items()
                          if k not in ("early_stopping_rounds", "eval_metric")}
            cal_model_i = XGBClassifier(**cal_params)
            cal_iso = CalibratedClassifierCV(cal_model_i, method="isotonic", cv=3)
            cal_iso.fit(X_train, y_train)
            iso_proba = cal_iso.predict_proba(X_test)[:, 1]
            results["isotonic"].append({
                "season": int(test_season),
                "auc": roc_auc_score(y_test, iso_proba),
                "log_loss": log_loss(y_test, iso_proba),
                "brier": brier_score_loss(y_test, iso_proba),
            })
        except Exception:
            results["isotonic"].append(results["uncalibrated"][-1].copy())

        print(
            f"  Season {test_season}: "
            f"Brier Uncal={uncal_brier:.4f} | Platt={results['platt'][-1]['brier']:.4f} | "
            f"Iso={results['isotonic'][-1]['brier']:.4f}"
        )

    return results


def print_calibration_summary(results: dict, model_name: str, metrics: list[str]):
    """Pretty-print comparison across calibration methods."""
    print(f"\n{'=' * 60}")
    print(f"📊 {model_name} — Calibration Summary")
    print("=" * 60)

    header = f"{'Method':<15}"
    for m in metrics:
        header += f"  {m:>12s}"
    print(header)
    print("-" * len(header))

    best_method = {}
    for method in ["uncalibrated", "platt", "isotonic"]:
        df = pd.DataFrame(results[method])
        row = f"{method:<15}"
        for m in metrics:
            val = df[m].mean()
            row += f"  {val:>12.4f}"
        print(row)

        for m in metrics:
            val = df[m].mean()
            is_lower_better = m in ("log_loss", "brier")
            if m not in best_method:
                best_method[m] = (method, val)
            elif is_lower_better and val < best_method[m][1]:
                best_method[m] = (method, val)
            elif not is_lower_better and val > best_method[m][1]:
                best_method[m] = (method, val)

    print(f"\n  Best methods:")
    for m, (method, val) in best_method.items():
        print(f"    {m}: {method} ({val:.4f})")

    return best_method


def main():
    print("=" * 60)
    print("PROBABILITY CALIBRATION ANALYSIS — Phase 3")
    print("=" * 60)

    # Result model calibration
    result_results = calibration_result_walkforward()
    result_best = print_calibration_summary(
        result_results, "RESULT MODEL",
        ["accuracy", "log_loss", "brier"]
    )

    # Over25 model calibration
    over_results = calibration_over25_walkforward()
    over_best = print_calibration_summary(
        over_results, "OVER/UNDER 2.5",
        ["auc", "log_loss", "brier"]
    )

    # ─── Save results ───
    cal_report = {
        "result_model": {
            method: {
                k: float(np.mean([r[k] for r in results]))
                for k in results[0].keys() if k != "season"
            }
            for method, results in result_results.items()
        },
        "over25_model": {
            method: {
                k: float(np.mean([r[k] for r in results]))
                for k in results[0].keys() if k != "season"
            }
            for method, results in over_results.items()
        },
        "recommended": {
            "result": result_best.get("log_loss", ("uncalibrated", 0))[0],
            "over25": over_best.get("brier", ("uncalibrated", 0))[0],
        }
    }

    report_path = OUTPUT_DIR / "calibration_report.json"
    with open(report_path, "w") as f:
        json.dump(cal_report, f, indent=2)

    print(f"\n📄 Calibration report: {report_path}")

    # ─── Recommendation ───
    print(f"\n{'=' * 60}")
    print("💡 RECOMMENDATION")
    print("=" * 60)
    print(f"  Result model:  {cal_report['recommended']['result']}")
    print(f"  Over25 model:  {cal_report['recommended']['over25']}")
    print(f"\n  Bu metotlar train_ensemble.py'de otomatik uygulanabilir.")


if __name__ == "__main__":
    main()
