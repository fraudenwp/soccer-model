"""
Baseline (7 feature, sabit ELO) vs Geliştirilmiş (40 feature, dinamik ELO)
doğrudan karşılaştırma.

Çalıştırma: python analysis/compare_baseline_vs_improved.py
"""
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, log_loss, f1_score,
    mean_absolute_error, roc_auc_score,
    classification_report
)
from pathlib import Path
import json

OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# ─── Dataset yolları ───
DATASET_V1 = "data/final_training_dataset.parquet"      # Baseline (merge of v1+v2, 7 feature)
DATASET_V2 = "data/final_training_dataset_2.parquet"     # Geliştirilmiş (40 feature)

# ─── Feature setleri ───
FEATURES_BASELINE = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
]

FEATURES_IMPROVED = [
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

GOALS_FEATURES_IMPROVED = [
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

# ─── Baseline parametreleri ───
BASELINE_PARAMS = {
    "objective": "multi:softprob",
    "num_class": 3,
    "n_estimators": 500,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "mlogloss",
    "random_state": 42,
    "verbosity": 0,
}

# ─── Geliştirilmiş parametreler ───
IMPROVED_PARAMS = {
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


def train_and_evaluate(df, features, params, model_name, use_weights=True):
    """Bir model eğit ve değerlendir."""
    feats = [f for f in features if f in df.columns]
    missing = set(features) - set(feats)
    if missing:
        print(f"  [~] {model_name}: {len(missing)} eksik feature atlandı: {missing}")

    split = int(len(df) * 0.8)
    X_train = df[feats].iloc[:split]
    X_test = df[feats].iloc[split:]
    y_train = df["target_class"].iloc[:split]
    y_test = df["target_class"].iloc[split:]

    if use_weights:
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
    else:
        weights = None

    uses_early_stop = "early_stopping_rounds" in params

    model = XGBClassifier(**params)
    if uses_early_stop:
        model.fit(
            X_train, y_train,
            sample_weight=weights,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )
    else:
        model.fit(X_train, y_train, sample_weight=weights)

    proba = model.predict_proba(X_test)
    preds = proba.argmax(axis=1)

    acc = accuracy_score(y_test, preds)
    ll = log_loss(y_test, proba)
    f1 = f1_score(y_test, preds, average="weighted")
    f1_macro = f1_score(y_test, preds, average="macro")

    return {
        "model": model_name,
        "features": len(feats),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": acc,
        "log_loss": ll,
        "weighted_f1": f1,
        "macro_f1": f1_macro,
        "report": classification_report(y_test, preds, target_names=["Away", "Draw", "Home"]),
    }


def compare_over25(df_v1, df_v2):
    """Over/Under model karşılaştırması."""
    results = []

    for df, feats, name in [
        (df_v1, FEATURES_BASELINE, "Baseline (7 feat)"),
        (df_v2, FEATURES_IMPROVED, "Improved (40 feat)"),
    ]:
        available = [f for f in feats if f in df.columns]
        df = df.copy()
        df["over25"] = (df["home_goals"] + df["away_goals"] > 2.5).astype(int)

        split = int(len(df) * 0.8)
        X_train = df[available].iloc[:split]
        X_test = df[available].iloc[split:]
        y_train = df["over25"].iloc[:split]
        y_test = df["over25"].iloc[split:]

        ratio = float(np.sum(y_train == 0)) / max(np.sum(y_train == 1), 1)

        model = XGBClassifier(
            n_estimators=1500, max_depth=4, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            reg_lambda=1.0, scale_pos_weight=ratio,
            early_stopping_rounds=80, eval_metric="logloss",
            random_state=42, verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        proba = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)

        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, proba),
            "log_loss": log_loss(y_test, proba),
        })

    return results


def compare_goals(df_v1, df_v2):
    """Gol modelleri karşılaştırması."""
    results = []
    for target in ["home_goals", "away_goals"]:
        for df, feats, name in [
            (df_v1, FEATURES_BASELINE, "Baseline"),
            (df_v2, GOALS_FEATURES_IMPROVED, "Improved"),
        ]:
            available = [f for f in feats if f in df.columns]
            split = int(len(df) * 0.8)

            model = XGBRegressor(
                objective="count:poisson", n_estimators=1500,
                max_depth=4, learning_rate=0.02,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                reg_lambda=1.0, early_stopping_rounds=80,
                random_state=42, verbosity=0,
            )
            model.fit(
                df[available].iloc[:split], df[target].iloc[:split],
                eval_set=[(df[available].iloc[split:], df[target].iloc[split:])],
                verbose=False,
            )
            pred = model.predict(df[available].iloc[split:])
            mae = mean_absolute_error(df[target].iloc[split:], pred)

            results.append({"target": target, "model": name, "mae": mae})

    return results


def main():
    print("=" * 70)
    print("BASELINE vs IMPROVED - KAPSAMLI KARŞILAŞTIRMA")
    print("=" * 70)

    # Veri yükle
    try:
        df_v1 = pd.read_parquet(DATASET_V1)
        print(f"\nBaseline dataset: {DATASET_V1} ({len(df_v1)} satır)")
    except FileNotFoundError:
        print(f"[~] {DATASET_V1} bulunamadı, v2 datasını baseline olarak da kullanıyorum")
        df_v1 = pd.read_parquet(DATASET_V2)

    df_v2 = pd.read_parquet(DATASET_V2)
    print(f"Improved dataset: {DATASET_V2} ({len(df_v2)} satır)")

    # ─── 1. Result Model Karşılaştırması ───
    print(f"\n{'='*70}")
    print("RESULT MODEL KARŞILAŞTIRMASI")
    print("=" * 70)

    baseline = train_and_evaluate(df_v1, FEATURES_BASELINE, BASELINE_PARAMS, "Baseline (7 feat, conservative)")
    improved = train_and_evaluate(df_v2, FEATURES_IMPROVED, IMPROVED_PARAMS, "Improved (40 feat, tuned)")

    # Aynı veri üzerinde sadece feature farkı
    feat_only = train_and_evaluate(df_v2, FEATURES_BASELINE, IMPROVED_PARAMS, "Same params, 7 feat (v2 data)")

    for r in [baseline, improved, feat_only]:
        print(f"\n--- {r['model']} ---")
        print(f"  Features: {r['features']} | Train: {r['train_size']} | Test: {r['test_size']}")
        print(f"  Accuracy:    {r['accuracy']:.4f}")
        print(f"  Log Loss:    {r['log_loss']:.4f}")
        print(f"  Weighted F1: {r['weighted_f1']:.4f}")
        print(f"  Macro F1:    {r['macro_f1']:.4f}")
        print(r["report"])

    # ─── 2. Over/Under Karşılaştırması ───
    print(f"\n{'='*70}")
    print("OVER/UNDER 2.5 KARŞILAŞTIRMASI")
    print("=" * 70)

    over_results = compare_over25(df_v1, df_v2)
    for r in over_results:
        print(f"  {r['model']:25s} | Acc={r['accuracy']:.4f} | AUC={r['roc_auc']:.4f} | LL={r['log_loss']:.4f}")

    # ─── 3. Goals Karşılaştırması ───
    print(f"\n{'='*70}")
    print("GOALS MODEL KARŞILAŞTIRMASI")
    print("=" * 70)

    goals_results = compare_goals(df_v1, df_v2)
    for r in goals_results:
        print(f"  {r['target']:12s} | {r['model']:10s} | MAE={r['mae']:.4f}")

    # ─── 4. Fark Özeti ───
    print(f"\n{'='*70}")
    print("FARK ÖZETİ")
    print("=" * 70)

    acc_diff = improved['accuracy'] - baseline['accuracy']
    ll_diff = improved['log_loss'] - baseline['log_loss']
    f1_diff = improved['weighted_f1'] - baseline['weighted_f1']

    sign = lambda x: "+" if x > 0 else ""
    print(f"  Accuracy:    {baseline['accuracy']:.4f} -> {improved['accuracy']:.4f} ({sign(acc_diff)}{acc_diff:.4f})")
    print(f"  Log Loss:    {baseline['log_loss']:.4f} -> {improved['log_loss']:.4f} ({sign(ll_diff)}{ll_diff:.4f})")
    print(f"  Weighted F1: {baseline['weighted_f1']:.4f} -> {improved['weighted_f1']:.4f} ({sign(f1_diff)}{f1_diff:.4f})")

    if acc_diff > 0:
        print(f"\n  [+] Accuracy {acc_diff:.2%} iyileşti!")
    else:
        print(f"\n  [~] Accuracy değişmedi veya düştü")

    if ll_diff < 0:
        print(f"  [+] Log Loss {abs(ll_diff):.4f} düştü (daha iyi)!")
    else:
        print(f"  [~] Log Loss arttı (daha kötü)")

    # JSON kaydet
    comparison = {
        "baseline": {k: v for k, v in baseline.items() if k != "report"},
        "improved": {k: v for k, v in improved.items() if k != "report"},
        "difference": {
            "accuracy": acc_diff,
            "log_loss": ll_diff,
            "weighted_f1": f1_diff,
        },
        "over25": over_results,
        "goals": goals_results,
    }

    with open(OUTPUT_DIR / "baseline_vs_improved.json", "w") as f:
        json.dump(comparison, f, indent=2, default=str)

    print(f"\nSonuçlar: {OUTPUT_DIR / 'baseline_vs_improved.json'}")


if __name__ == "__main__":
    main()
