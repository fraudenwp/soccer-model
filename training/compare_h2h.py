"""H2H eklemenin etkisini karşılaştır."""
import pandas as pd
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, log_loss

df = pd.read_parquet("data/final_training_dataset_2.parquet")

FEATURES_OLD = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg", "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5", "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2", "home_consistency", "away_consistency",
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0", "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
]

FEATURES_NEW = FEATURES_OLD + [
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_home_goals_avg", "h2h_away_goals_avg",
]

split = int(len(df) * 0.8)
y_train = df["target_class"].iloc[:split]
y_test = df["target_class"].iloc[split:]
weights = compute_sample_weight("balanced", y_train)

for name, feats in [("32 feat (H2H yok)", FEATURES_OLD), ("40 feat (H2H var)", FEATURES_NEW)]:
    X_tr = df[feats].iloc[:split]
    X_te = df[feats].iloc[split:]

    model = XGBClassifier(
        objective="multi:softprob", num_class=3, n_estimators=2000,
        max_depth=4, learning_rate=0.02, gamma=0.3, min_child_weight=5,
        subsample=0.75, colsample_bytree=0.7, reg_alpha=0.05, reg_lambda=2.0,
        early_stopping_rounds=100, eval_metric="mlogloss", random_state=42, verbosity=0
    )
    model.fit(X_tr, y_train, sample_weight=weights, eval_set=[(X_te, y_test)], verbose=False)

    proba = model.predict_proba(X_te)
    preds = proba.argmax(axis=1)

    sep = "=" * 50
    print(f"\n{sep}")
    print(name)
    print(sep)
    print(classification_report(y_test, preds, target_names=["Away", "Draw", "Home"]))
    print(f"Log Loss: {log_loss(y_test, proba):.4f}")

    if "H2H var" in name:
        imp = pd.DataFrame({"feature": feats, "importance": model.feature_importances_})
        imp = imp.sort_values("importance", ascending=False)
        h2h = imp[imp["feature"].str.startswith("h2h")]
        print("H2H Feature Importance:")
        print(h2h.to_string(index=False))
