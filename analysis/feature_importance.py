"""
Tüm modellerin feature importance analizi.
Çalıştırma: python analysis/feature_importance.py
"""
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

MODELS_DIR = Path("models2")
OUTPUT_DIR = Path("analysis/results")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def extract_and_visualize():
    models = {}
    model_files = {
        "Result": "result_model_xgb.pkl",
        "Home Goals": "home_goals_model_xgb.pkl",
        "Away Goals": "away_goals_model_xgb.pkl",
        "Over 2.5": "over25_model_xgb.pkl",
    }

    for name, filename in model_files.items():
        path = MODELS_DIR / filename
        if path.exists():
            models[name] = joblib.load(path)
            print(f"[+] {name}: {len(models[name].feature_importances_)} features")
        else:
            print(f"[~] {name}: {path} bulunamadı")

    if not models:
        print("[!] Hiçbir model bulunamadı!")
        return

    # ─── Feature importance grafikleri ───
    n_models = len(models)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Feature Importance - Tüm Modeller", fontsize=16, fontweight="bold")

    for idx, (name, model) in enumerate(models.items()):
        ax = axes[idx // 2, idx % 2]

        importances = model.feature_importances_
        n_feats = len(importances)

        try:
            feature_names = model.get_booster().feature_names
            if feature_names is None:
                feature_names = [f"f{i}" for i in range(n_feats)]
        except Exception:
            feature_names = [f"f{i}" for i in range(n_feats)]

        imp_df = pd.DataFrame({
            "feature": feature_names[:n_feats],
            "importance": importances
        }).sort_values("importance", ascending=True)

        top_n = min(15, len(imp_df))
        plot_df = imp_df.tail(top_n)

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(plot_df)))
        ax.barh(plot_df["feature"], plot_df["importance"], color=colors)
        ax.set_title(f"{name}", fontweight="bold")
        ax.set_xlabel("Importance")

        for i, (_, row) in enumerate(plot_df.iterrows()):
            ax.text(row["importance"], i, f" {row['importance']:.3f}", va="center", fontsize=8)

    for idx in range(len(models), 4):
        axes[idx // 2, idx % 2].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance_all_models.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nGrafik: {OUTPUT_DIR / 'feature_importance_all_models.png'}")

    # ─── Özet tablo ───
    print(f"\n{'='*60}")
    print("FEATURE IMPORTANCE ÖZET")
    print("=" * 60)

    for name, model in models.items():
        importances = model.feature_importances_
        n_feats = len(importances)
        try:
            feature_names = model.get_booster().feature_names or [f"f{i}" for i in range(n_feats)]
        except Exception:
            feature_names = [f"f{i}" for i in range(n_feats)]

        imp_df = pd.DataFrame({
            "feature": feature_names[:n_feats],
            "importance": importances
        }).sort_values("importance", ascending=False)

        print(f"\n--- {name} (Top 10) ---")
        print(imp_df.head(10).to_string(index=False))

        low = imp_df[imp_df["importance"] < 0.01]
        if len(low) > 0:
            print(f"  [~] <1% importance: {low['feature'].tolist()}")

    # CSV kaydet
    summary_parts = []
    for name, model in models.items():
        importances = model.feature_importances_
        n_feats = len(importances)
        try:
            feature_names = model.get_booster().feature_names or [f"f{i}" for i in range(n_feats)]
        except Exception:
            feature_names = [f"f{i}" for i in range(n_feats)]

        for feat, imp in zip(feature_names[:n_feats], importances):
            summary_parts.append({"model": name, "feature": feat, "importance": imp})

    pd.DataFrame(summary_parts).to_csv(OUTPUT_DIR / "feature_importance_detail.csv", index=False)
    print(f"\nDetay: {OUTPUT_DIR / 'feature_importance_detail.csv'}")


if __name__ == "__main__":
    extract_and_visualize()
