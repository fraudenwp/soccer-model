"""
Hyperparameter Tuning - TimeSeriesSplit CV ile tüm modeller için optimal parametre arama.

Çalıştırma: python TEST_2/hyperparameter_tuning.py
"""

import pandas as pd
import numpy as np
import json
import time
from itertools import product
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, f1_score, mean_absolute_error, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

# ─── Veri Yükleme ───
df = pd.read_parquet("data/final_training_dataset_2.parquet")

RESULT_FEATURES = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
]

GOALS_FEATURES = [f for f in RESULT_FEATURES
                  if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate", "pois_draw_prob")]

OVER_FEATURES = [f for f in RESULT_FEATURES
                 if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate")]

df["total_goals"] = df["home_goals"] + df["away_goals"]
df["over25"] = (df["total_goals"] > 2.5).astype(int)


# ─── Parametre Grid'leri ───
RESULT_GRID = {
    "max_depth":        [4, 5, 6, 7],
    "learning_rate":    [0.01, 0.02, 0.03, 0.05],
    "subsample":        [0.75, 0.85, 0.95],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "min_child_weight": [3, 5, 7],
    "gamma":            [0.1, 0.3, 0.5],
    "reg_lambda":       [1.0, 2.0, 3.0],
}

GOALS_GRID = {
    "max_depth":        [4, 5, 6],
    "learning_rate":    [0.01, 0.02, 0.03],
    "subsample":        [0.8, 0.9],
    "colsample_bytree": [0.7, 0.8],
    "min_child_weight": [3, 5, 7],
    "reg_lambda":       [1.0, 2.0],
}

OVER_GRID = GOALS_GRID.copy()


def random_search(grid: dict, n_samples: int) -> list[dict]:
    """Grid'den rastgele n_samples kombinasyon seç."""
    rng = np.random.RandomState(42)
    keys = list(grid.keys())
    samples = []
    for _ in range(n_samples):
        params = {k: rng.choice(grid[k]) for k in keys}
        samples.append(params)
    return samples


# ─── 1. RESULT MODEL TUNING ───
def tune_result_model(n_iter=60):
    print("=" * 70)
    print("🏆 RESULT MODEL - Hyperparameter Tuning")
    print("=" * 70)

    X = df[RESULT_FEATURES].values
    y = df["target_class"].values

    tscv = TimeSeriesSplit(n_splits=4)
    candidates = random_search(RESULT_GRID, n_iter)

    results = []
    best_logloss = 999
    best_params = None

    for i, params in enumerate(candidates):
        fold_logloss = []
        fold_draw_f1 = []
        fold_macro_f1 = []

        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            weights = compute_sample_weight("balanced", y_tr)

            model = XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                n_estimators=2000,
                early_stopping_rounds=60,
                eval_metric="mlogloss",
                random_state=42,
                verbosity=0,
                **params
            )
            model.fit(X_tr, y_tr, sample_weight=weights,
                      eval_set=[(X_val, y_val)], verbose=False)

            proba = model.predict_proba(X_val)
            preds = proba.argmax(axis=1)

            fold_logloss.append(log_loss(y_val, proba))
            fold_draw_f1.append(f1_score(y_val, preds, average=None)[1])
            fold_macro_f1.append(f1_score(y_val, preds, average="macro"))

        mean_ll = np.mean(fold_logloss)
        mean_draw = np.mean(fold_draw_f1)
        mean_macro = np.mean(fold_macro_f1)

        results.append({**params, "logloss": mean_ll, "draw_f1": mean_draw, "macro_f1": mean_macro})

        if mean_ll < best_logloss:
            best_logloss = mean_ll
            best_params = params
            print(f"  [{i+1:3d}/{n_iter}] ★ LogLoss={mean_ll:.4f}  Draw-F1={mean_draw:.3f}  Macro-F1={mean_macro:.3f}  {params}")
        elif (i + 1) % 10 == 0:
            print(f"  [{i+1:3d}/{n_iter}]   LogLoss={mean_ll:.4f}  (best={best_logloss:.4f})")

    # En iyi 5 sonucu göster
    results_df = pd.DataFrame(results).sort_values("logloss")
    print(f"\n📊 Top 5 Sonuç (LogLoss bazlı):")
    print(results_df.head().to_string(index=False))

    print(f"\n✅ En İyi Parametreler: {best_params}")
    print(f"   LogLoss: {best_logloss:.4f}")
    return best_params, results_df


# ─── 2. GOALS MODEL TUNING ───
def tune_goals_model(target_col, model_name, n_iter=40):
    print(f"\n{'=' * 70}")
    print(f"⚽ {model_name} - Hyperparameter Tuning")
    print("=" * 70)

    X = df[GOALS_FEATURES].values
    y = df[target_col].values

    tscv = TimeSeriesSplit(n_splits=4)
    candidates = random_search(GOALS_GRID, n_iter)

    results = []
    best_mae = 999
    best_params = None

    for i, params in enumerate(candidates):
        fold_mae = []

        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            model = XGBRegressor(
                objective="count:poisson",
                n_estimators=1500,
                early_stopping_rounds=60,
                random_state=42,
                verbosity=0,
                **params
            )
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

            preds = model.predict(X_val)
            fold_mae.append(mean_absolute_error(y_val, preds))

        mean_mae = np.mean(fold_mae)
        results.append({**params, "mae": mean_mae})

        if mean_mae < best_mae:
            best_mae = mean_mae
            best_params = params
            print(f"  [{i+1:3d}/{n_iter}] ★ MAE={mean_mae:.4f}  {params}")
        elif (i + 1) % 10 == 0:
            print(f"  [{i+1:3d}/{n_iter}]   MAE={mean_mae:.4f}  (best={best_mae:.4f})")

    results_df = pd.DataFrame(results).sort_values("mae")
    print(f"\n📊 Top 5 Sonuç:")
    print(results_df.head().to_string(index=False))

    print(f"\n✅ En İyi Parametreler: {best_params}")
    print(f"   MAE: {best_mae:.4f}")
    return best_params, results_df


# ─── 3. OVER/UNDER MODEL TUNING ───
def tune_over_model(n_iter=40):
    print(f"\n{'=' * 70}")
    print(f"📈 OVER/UNDER 2.5 - Hyperparameter Tuning")
    print("=" * 70)

    X = df[OVER_FEATURES].values
    y = df["over25"].values

    tscv = TimeSeriesSplit(n_splits=4)
    candidates = random_search(OVER_GRID, n_iter)

    results = []
    best_auc = 0
    best_params = None

    for i, params in enumerate(candidates):
        fold_auc = []

        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            ratio = float(np.sum(y_tr == 0)) / max(np.sum(y_tr == 1), 1)

            model = XGBClassifier(
                n_estimators=1500,
                early_stopping_rounds=60,
                eval_metric="logloss",
                scale_pos_weight=ratio,
                random_state=42,
                verbosity=0,
                **params
            )
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

            probs = model.predict_proba(X_val)[:, 1]
            fold_auc.append(roc_auc_score(y_val, probs))

        mean_auc = np.mean(fold_auc)
        results.append({**params, "auc": mean_auc})

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_params = params
            print(f"  [{i+1:3d}/{n_iter}] ★ AUC={mean_auc:.4f}  {params}")
        elif (i + 1) % 10 == 0:
            print(f"  [{i+1:3d}/{n_iter}]   AUC={mean_auc:.4f}  (best={best_auc:.4f})")

    results_df = pd.DataFrame(results).sort_values("auc", ascending=False)
    print(f"\n📊 Top 5 Sonuç:")
    print(results_df.head().to_string(index=False))

    print(f"\n✅ En İyi Parametreler: {best_params}")
    print(f"   AUC: {best_auc:.4f}")
    return best_params, results_df


# ─── MAIN ───
if __name__ == "__main__":
    start = time.time()

    print("🔧 Hyperparameter Tuning Başlıyor...")
    print(f"   Dataset: {len(df)} satır, TimeSeriesSplit 4-fold CV\n")

    # 1. Result Model
    result_best, result_df = tune_result_model(n_iter=60)

    # 2. Goals Models
    home_goals_best, home_goals_df = tune_goals_model("home_goals", "HOME GOALS MODEL", n_iter=40)
    away_goals_best, away_goals_df = tune_goals_model("away_goals", "AWAY GOALS MODEL", n_iter=40)

    # 3. Over/Under Model
    over_best, over_df = tune_over_model(n_iter=40)

    # ─── Sonuçları Kaydet ───
    best_params_all = {
        "result_model": result_best,
        "home_goals_model": home_goals_best,
        "away_goals_model": away_goals_best,
        "over25_model": over_best,
    }

    with open("models2/best_hyperparameters.json", "w") as f:
        json.dump(best_params_all, f, indent=2, default=str)

    elapsed = time.time() - start

    print(f"\n{'=' * 70}")
    print(f"🎯 TUNING TAMAMLANDI - {elapsed/60:.1f} dakika")
    print("=" * 70)
    print(f"\nSonuçlar kaydedildi: models2/best_hyperparameters.json")
    print(json.dumps(best_params_all, indent=2, default=str))
