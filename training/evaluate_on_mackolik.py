"""
Mevcut models2/ modellerini mackolik_training_dataset.parquet üzerinde değerlendir.

Önce build_mackolik_dataset.py çalıştırılmış olmalı.
Çalıştır: python -m training.evaluate_on_mackolik
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)

ROOT       = Path(__file__).resolve().parents[1]
DATASET    = ROOT / "data" / "mackolik_training_dataset.parquet"
MODELS_DIR = ROOT / "models2"

_SEP = "─" * 56


def _section(title: str) -> None:
    print(f"\n{_SEP}\n  {title}\n{_SEP}")


def _load() -> tuple[dict, dict, dict, dict, pd.DataFrame]:
    if not DATASET.exists():
        raise FileNotFoundError(
            f"{DATASET} bulunamadı.\n"
            "Önce: python -m training.build_mackolik_dataset"
        )
    df = pd.read_parquet(DATASET)

    models = {
        "result":     joblib.load(MODELS_DIR / "result_model_xgb.pkl"),
        "home_goals": joblib.load(MODELS_DIR / "home_goals_model_xgb.pkl"),
        "away_goals": joblib.load(MODELS_DIR / "away_goals_model_xgb.pkl"),
        "over25":     joblib.load(MODELS_DIR / "over25_model_xgb.pkl"),
    }
    with open(MODELS_DIR / "result_model_config.json") as f:
        result_cfg = json.load(f)
    with open(MODELS_DIR / "over25_model_config.json") as f:
        over_cfg = json.load(f)
    with open(MODELS_DIR / "pruned_features.json") as f:
        feats = json.load(f)

    return models, result_cfg, over_cfg, feats, df


def _eval_result(y_true: np.ndarray, y_proba: np.ndarray) -> None:
    y_pred = y_proba.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    ll  = log_loss(y_true, y_proba)
    f1  = f1_score(y_true, y_pred, average="macro")
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    print(f"\n  Accuracy   : {acc * 100:.2f}%")
    print(f"  Log-Loss   : {ll:.4f}")
    print(f"  F1 (macro) : {f1:.4f}")

    print(f"\n  Confusion Matrix  (satır=gerçek, sütun=tahmin)")
    print(f"  {'':17s}  Dep  Ber  Ev")
    for i, name in enumerate(["Deplasman      ", "Beraberlik     ", "Ev Galibiyeti  "]):
        print(f"  {name}: {cm[i]}")

    print(f"\n  Per-class accuracy:")
    for cls, name in [(0, "Deplasman"), (1, "Beraberlik"), (2, "Ev Galibiyeti")]:
        mask = y_true == cls
        if mask.sum():
            print(f"    {name:15s}: {(y_pred[mask] == cls).mean() * 100:.1f}%  (n={mask.sum():,})")


def _eval_over(y_true: np.ndarray, p_over: np.ndarray) -> None:
    y_pred = (p_over >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    ll  = log_loss(y_true, np.column_stack([1 - p_over, p_over]))
    auc = roc_auc_score(y_true, p_over)

    print(f"\n  Accuracy   : {acc * 100:.2f}%")
    print(f"  Log-Loss   : {ll:.4f}")
    print(f"  ROC-AUC    : {auc:.4f}")
    print(f"  Over oranı — Gerçek: {y_true.mean() * 100:.1f}%  |  Tahmin: {y_pred.mean() * 100:.1f}%")


def main() -> None:
    print("Yükleniyor...")
    models, result_cfg, over_cfg, feats, df = _load()
    print(f"  {len(df):,} maç | {df['sub_league'].nunique()} lig")

    GOALS_FEATS   = feats["goals_features"]
    # Her model kendi config'inden feature listesini alır
    RESULT_FEATS  = result_cfg["features"]
    OVER_FEATS    = over_cfg["features"]
    DRAW_BIAS     = result_cfg.get("draw_bias", 0.0)

    # Cold-start filtresi: her iki takımın da en az 1 maçı olsun
    df = df[(df["home_ppg"] > 0) & (df["away_ppg"] > 0)].copy()
    print(f"  Filtreden geçen (ppg > 0): {len(df):,} maç")

    # ── Goals tahminleri ──────────────────────────────────────────────────────
    g_cols = [c for c in GOALS_FEATS if c in df.columns]
    X_g = df[g_cols]
    df["pred_home_goals"]  = models["home_goals"].predict(X_g)
    df["pred_away_goals"]  = models["away_goals"].predict(X_g)
    df["pred_total_goals"] = df["pred_home_goals"] + df["pred_away_goals"]

    # ── Result tahmini — config'deki feature sırası korunur ──────────────────
    r_cols = [c for c in RESULT_FEATS if c in df.columns]
    result_proba = models["result"].predict_proba(df[r_cols])

    if DRAW_BIAS > 0:
        result_proba[:, 1] += DRAW_BIAS
        result_proba /= result_proba.sum(axis=1, keepdims=True)

    # ── Over/Under tahmini — config'deki feature sırası korunur ──────────────
    o_cols = [c for c in OVER_FEATS if c in df.columns]
    p_over = models["over25"].predict_proba(df[o_cols])[:, 1]

    # ── Targets ───────────────────────────────────────────────────────────────
    y_result = df["target_class"].values
    y_over   = ((df["home_goals"] + df["away_goals"]) > 2.5).astype(int).values

    # ── Sonuçlar ──────────────────────────────────────────────────────────────
    _section("MAÇ SONUCU MODELİ  (0=Dep  1=Ber  2=Ev)")
    _eval_result(y_result, result_proba)

    _section("ÜST/ALT 2.5 MODELİ")
    _eval_over(y_over, p_over)

    _section("GOL TAHMİN MODELİ  (MAE)")
    print(f"\n  Ev Sahibi MAE  : {mean_absolute_error(df['home_goals'], df['pred_home_goals']):.4f}")
    print(f"  Deplasman MAE  : {mean_absolute_error(df['away_goals'], df['pred_away_goals']):.4f}")

    # ── Lig bazında accuracy ───────────────────────────────────────────────────
    _section("LİG BAZINDA ACCURACY  (maç sonucu)")
    df["pred_result"] = result_proba.argmax(axis=1)
    df["correct"]     = df["pred_result"] == df["target_class"]
    lig = (
        df.groupby("sub_league")["correct"]
        .agg(acc="mean", n="count")
        .sort_values("n", ascending=False)
    )
    print()
    for lig_name, row in lig.head(15).iterrows():
        bar = "█" * int(row["acc"] * 20)
        print(f"  {lig_name:30s}  {row['acc']*100:5.1f}%  {bar}  (n={row['n']:,})")

    # ── Özet ──────────────────────────────────────────────────────────────────
    _section("ÖZET")
    print(f"\n  Değerlendirilen maç  : {len(df):,}")
    print(f"  Draw bias            : {DRAW_BIAS}")
    print(f"  Eksik feature sayısı : "
          f"{sum(1 for c in RESULT_FEATS + OVER_FEATS if c not in df.columns)}")
    print(f"\n{_SEP}\n")


if __name__ == "__main__":
    main()
