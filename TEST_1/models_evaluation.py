"""
Tüm 4 modelin kapsamlı değerlendirmesi.
Çalıştırma: python TEST_1/models_evaluation.py
"""
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, log_loss, brier_score_loss,
    mean_absolute_error, mean_squared_error,
    roc_auc_score, accuracy_score, f1_score,
    confusion_matrix
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path

# ─── Konfigürasyon ───
DATASET_PATH = "data/final_training_dataset.parquet"
MODELS_DIR = Path("models1")

FEATURES = [
    "elo_diff", "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5"
]


def main():
    df = pd.read_parquet(DATASET_PATH)

    RESULT_MODEL = joblib.load(MODELS_DIR / "result_model_xgb.pkl")
    HOME_MODEL = joblib.load(MODELS_DIR / "home_goals_model_xgb.pkl")
    AWAY_MODEL = joblib.load(MODELS_DIR / "away_goals_model_xgb.pkl")
    OVER_MODEL = joblib.load(MODELS_DIR / "over25_model_xgb.pkl")

    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test = df.iloc[split:]

    X_test = test[FEATURES]
    y_test = test["target_class"]

    pred = RESULT_MODEL.predict(X_test)
    proba = RESULT_MODEL.predict_proba(X_test)

    # ─── Result Model ───
    print("=" * 60)
    print("RESULT MODEL (Maç Sonucu) - Baseline (7 feature)")
    print("=" * 60)
    print(classification_report(y_test, pred, target_names=["Away", "Draw", "Home"]))

    ll = log_loss(y_test, proba, labels=[0, 1, 2])
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average='weighted')
    print(f"Accuracy:    {acc:.4f}")
    print(f"LogLoss:     {ll:.4f}")
    print(f"Weighted F1: {f1:.4f}")

    # BRIER
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = 3

    brier_scores = []
    for i in range(n_classes):
        bs = brier_score_loss(y_test_bin[:, i], proba[:, i])
        brier_scores.append(bs)
    print(f"Brier Score Ortalaması: {np.mean(brier_scores):.4f}")
    print(f"  Deplasman: {brier_scores[0]:.4f} | Beraberlik: {brier_scores[1]:.4f} | Ev: {brier_scores[2]:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, pred)
    print(f"\nConfusion Matrix:")
    print(f"         Pred Away  Pred Draw  Pred Home")
    for i, label in enumerate(["Away ", "Draw ", "Home "]):
        print(f"  {label}  {cm[i]}")

    print("\n### ---------------------------")

    # ─── Goals Models ───
    y_home = test["home_goals"]
    home_pred = HOME_MODEL.predict(X_test)
    print(f"HOME MAE:  {mean_absolute_error(y_home, home_pred):.4f}")
    print(f"HOME RMSE: {np.sqrt(mean_squared_error(y_home, home_pred)):.4f}")

    y_away = test["away_goals"]
    away_pred = AWAY_MODEL.predict(X_test)
    print(f"AWAY MAE:  {mean_absolute_error(y_away, away_pred):.4f}")
    print(f"AWAY RMSE: {np.sqrt(mean_squared_error(y_away, away_pred)):.4f}")

    print("### ---------------------------")

    # ─── Over/Under ───
    y_over = (test["home_goals"] + test["away_goals"] > 2.5).astype(int)
    pred_over = OVER_MODEL.predict(X_test)
    proba_over = OVER_MODEL.predict_proba(X_test)[:, 1]

    print(f"Over 2.5 Accuracy: {accuracy_score(y_over, pred_over):.4f}")
    print(f"Over 2.5 ROC AUC:  {roc_auc_score(y_over, proba_over):.4f}")

    # ─── CALIBRATION CURVE FIX: proba kullanılacak, y_test_bin değil ───
    class_names = ["Deplasman (0)", "Beraberlik (1)", "Ev Sahibi (2)"]

    plt.figure(figsize=(10, 10))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    for i in range(n_classes):
        prob_true, prob_pred = calibration_curve(
            y_test_bin[:, i], proba[:, i], n_bins=10  # FIX: proba[:, i]
        )
        plt.plot(prob_pred, prob_true, marker="o", label=class_names[i])

    plt.xlabel("Predicted Probability")
    plt.ylabel("True Fraction")
    plt.title("Calibration Curve - Baseline Model")
    plt.legend()
    plt.grid()

    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "calibration_baseline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nCalibration curve saved: {output_dir / 'calibration_baseline.png'}")

    # ─── Sonuçları kaydet ───
    results = {
        "model": "baseline_v1",
        "features": len(FEATURES),
        "accuracy": acc,
        "log_loss": ll,
        "weighted_f1": f1,
        "brier_mean": np.mean(brier_scores),
        "home_mae": mean_absolute_error(y_home, home_pred),
        "away_mae": mean_absolute_error(y_away, away_pred),
        "over25_acc": accuracy_score(y_over, pred_over),
        "over25_auc": roc_auc_score(y_over, proba_over),
    }

    with open(output_dir / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Results saved: {output_dir / 'baseline_results.json'}")
    return results


if __name__ == "__main__":
    main()