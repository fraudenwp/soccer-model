"""
SHAP Explanations — Phase 3 Step 3.

Her model için SHAP değerlerini hesaplar, summary plot ve
feature interaction analizi üretir.

Çalıştırma: python analysis/shap_analysis.py
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")

# ─── Paths ───
DATASET = "data/final_training_dataset_2.parquet"
MODELS_DIR = Path("models2")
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

META_FEATURES = ["pred_home_goals", "pred_away_goals", "pred_total_goals"]


def _load_model(name: str):
    """Load a trained model from models2/."""
    path = MODELS_DIR / f"{name}_model_xgb.pkl"
    if not path.exists():
        print(f"  [!] Model bulunamadı: {path}")
        return None
    model = joblib.load(path)
    print(f"  [+] {name} model yüklendi ({path})")
    return model


def shap_analysis_tree(model, X: pd.DataFrame, model_name: str, class_names=None):
    """
    TreeSHAP analysis for a single model.
    Returns mean absolute SHAP values per feature.
    """
    print(f"\n{'=' * 60}")
    print(f"🔍 SHAP Analysis — {model_name}")
    print("=" * 60)

    # TreeSHAP explainer (exact, fast for tree models)
    explainer = shap.TreeExplainer(model)

    # Use a subsample for speed
    n_sample = min(2000, len(X))
    X_sample = X.sample(n=n_sample, random_state=42)

    shap_values_raw = explainer.shap_values(X_sample)

    # Normalize shape: convert 3D array or list to standard format
    if isinstance(shap_values_raw, np.ndarray) and shap_values_raw.ndim == 3:
        # (n_samples, n_features, n_classes) → list of [n_samples, n_features]
        shap_values_list = [shap_values_raw[:, :, c] for c in range(shap_values_raw.shape[2])]
        is_multi = True
    elif isinstance(shap_values_raw, list):
        shap_values_list = shap_values_raw
        is_multi = len(shap_values_list) > 1
    else:
        shap_values_list = [shap_values_raw]
        is_multi = False

    # ─── Summary Plot ───
    fig_path = OUTPUT_DIR / f"shap_summary_{model_name}.png"

    if is_multi:
        # Multi-class summary bar
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values_list, X_sample,
            class_names=class_names or [f"Class {i}" for i in range(len(shap_values_list))],
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.title(f"SHAP Feature Importance — {model_name}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()

        # Per-class beeswarm
        for cls_idx, cls_name in enumerate(class_names or []):
            if cls_idx >= len(shap_values_list):
                break
            fig_cls_path = OUTPUT_DIR / f"shap_beeswarm_{model_name}_{cls_name}.png"
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values_list[cls_idx], X_sample,
                plot_type="dot",
                show=False,
                max_display=20,
            )
            plt.title(f"SHAP Beeswarm — {model_name} ({cls_name})", fontsize=14, fontweight="bold")
            plt.tight_layout()
            plt.savefig(fig_cls_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  📊 {fig_cls_path}")

        # Mean absolute SHAP across all classes
        mean_abs = np.mean(
            np.array([np.abs(sv).mean(axis=0) for sv in shap_values_list]),
            axis=0
        )
    else:
        # Binary / regression
        sv = shap_values_list[0]
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            sv, X_sample,
            plot_type="dot",
            show=False,
            max_display=20,
        )
        plt.title(f"SHAP Beeswarm — {model_name}", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()

        mean_abs = np.abs(sv).mean(axis=0)

    print(f"  📊 {fig_path}")

    # ─── Feature importance table ───
    imp_df = pd.DataFrame({
        "feature": X_sample.columns.tolist(),
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)

    print(f"\n  --- Top 20 SHAP Features ({model_name}) ---")
    for rank, (_, row) in enumerate(imp_df.head(20).iterrows(), 1):
        print(f"  {rank:2d}. {row['feature']:35s} {row['mean_abs_shap']:.5f}")

    return imp_df


def shap_interaction_analysis(model, X: pd.DataFrame, model_name: str):
    """Top feature interaction pairs from SHAP interaction values."""
    print(f"\n  📐 Interaction analysis — {model_name}")

    explainer = shap.TreeExplainer(model)
    n_sample = min(500, len(X))
    X_sample = X.sample(n=n_sample, random_state=42)

    try:
        interaction_values = explainer.shap_interaction_values(X_sample)

        if isinstance(interaction_values, np.ndarray) and interaction_values.ndim == 4:
            # (n_samples, n_features, n_features, n_classes) → take mean across classes
            interaction_values = interaction_values.mean(axis=-1)
        elif isinstance(interaction_values, list):
            # Multi-class: take first class
            interaction_values = interaction_values[0]

        # Mean absolute interaction
        mean_interaction = np.abs(interaction_values).mean(axis=0)
        np.fill_diagonal(mean_interaction, 0)

        features = X_sample.columns.tolist()
        interactions = []
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                interactions.append({
                    "feature_1": features[i],
                    "feature_2": features[j],
                    "interaction_strength": mean_interaction[i, j],
                })

        inter_df = pd.DataFrame(interactions).sort_values(
            "interaction_strength", ascending=False
        )

        print(f"  --- Top 10 Interactions ({model_name}) ---")
        for _, row in inter_df.head(10).iterrows():
            print(
                f"    {row['feature_1']:25s} ↔ {row['feature_2']:25s} "
                f"{row['interaction_strength']:.5f}"
            )

        return inter_df
    except Exception as e:
        print(f"  [!] Interaction analysis failed: {e}")
        return pd.DataFrame()


def main():
    print("=" * 60)
    print("SHAP EXPLANATIONS — Phase 3")
    print("=" * 60)

    df = pd.read_parquet(DATASET)

    # Prepare feature sets
    result_feats = [f for f in RESULT_FEATURES if f in df.columns]
    goals_feats = [f for f in GOALS_FEATURES if f in df.columns]

    # Use test set (last 20% chronologically)
    split = int(len(df) * 0.8)
    test_df = df.iloc[split:]

    all_importance = []

    # ─── 1. Result Model ───
    result_model = _load_model("result")
    if result_model is not None:
        # Check if model uses meta features
        try:
            booster_feats = result_model.get_booster().feature_names
            if booster_feats and "pred_home_goals" in booster_feats:
                # Need meta features — use model's own features
                feats = booster_feats
                X = test_df[[f for f in feats if f in test_df.columns]]
                # If meta features missing, generate them
                if "pred_home_goals" not in test_df.columns:
                    h_model = _load_model("home_goals")
                    a_model = _load_model("away_goals")
                    if h_model and a_model:
                        X_g = test_df[goals_feats]
                        test_df = test_df.copy()
                        test_df["pred_home_goals"] = h_model.predict(X_g)
                        test_df["pred_away_goals"] = a_model.predict(X_g)
                        test_df["pred_total_goals"] = test_df["pred_home_goals"] + test_df["pred_away_goals"]
                X = test_df[[f for f in feats if f in test_df.columns]]
            else:
                X = test_df[result_feats]
        except Exception:
            X = test_df[result_feats]

        imp = shap_analysis_tree(
            result_model, X, "Result",
            class_names=["Away Win", "Draw", "Home Win"]
        )
        imp["model"] = "result"
        all_importance.append(imp)

        shap_interaction_analysis(result_model, X, "Result")

    # ─── 2. Home Goals Model ───
    home_model = _load_model("home_goals")
    if home_model is not None:
        X = test_df[goals_feats]
        imp = shap_analysis_tree(home_model, X, "Home_Goals")
        imp["model"] = "home_goals"
        all_importance.append(imp)

    # ─── 3. Away Goals Model ───
    away_model = _load_model("away_goals")
    if away_model is not None:
        X = test_df[goals_feats]
        imp = shap_analysis_tree(away_model, X, "Away_Goals")
        imp["model"] = "away_goals"
        all_importance.append(imp)

    # ─── 4. Over 2.5 Model ───
    over_model = _load_model("over25")
    if over_model is not None:
        try:
            booster_feats = over_model.get_booster().feature_names
            if booster_feats and "pred_home_goals" in booster_feats:
                X = test_df[[f for f in booster_feats if f in test_df.columns]]
            else:
                over_feats = [f for f in RESULT_FEATURES if f in df.columns
                              and f not in ("home_draw_rate", "away_draw_rate",
                                            "combined_draw_rate", "h2h_draws",
                                            "h2h_draw_rate", "h2h_home_win_rate")]
                X = test_df[over_feats]
        except Exception:
            over_feats = [f for f in RESULT_FEATURES if f in df.columns]
            X = test_df[over_feats]

        imp = shap_analysis_tree(over_model, X, "Over25")
        imp["model"] = "over25"
        all_importance.append(imp)

    # ─── Save combined SHAP importance ───
    if all_importance:
        combined = pd.concat(all_importance, ignore_index=True)
        combined.to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)
        print(f"\n📄 Combined SHAP importance: {OUTPUT_DIR / 'shap_importance.csv'}")

    # ─── Cross-model comparison (top features) ───
    print(f"\n{'=' * 60}")
    print("📊 CROSS-MODEL SHAP COMPARISON — Top 10 per model")
    print("=" * 60)

    for imp_df in all_importance:
        model_name = imp_df["model"].iloc[0]
        top10 = imp_df.head(10)
        print(f"\n  {model_name}:")
        for rank, (_, row) in enumerate(top10.iterrows(), 1):
            bar = "█" * int(row["mean_abs_shap"] * 200)
            print(f"    {rank:2d}. {row['feature']:30s} {bar} {row['mean_abs_shap']:.4f}")

    print(f"\n{'=' * 60}")
    print("✅ SHAP ANALYSIS TAMAMLANDI")
    print("=" * 60)
    print(f"  Plots: {OUTPUT_DIR}/shap_*.png")
    print(f"  Data:  {OUTPUT_DIR}/shap_importance.csv")


if __name__ == "__main__":
    main()
