"""
48k Mackolik + 6k Sportmonks verisini birleştirerek modelleri yeniden eğit.
Sonuçlar models3/ dizinine kaydedilir (models2/ korunur).

Çalıştır: python -m training.train_on_mackolik
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ─── Paths ───────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parents[1]
MACKOLIK_DS  = ROOT / "data" / "mackolik_training_dataset.parquet"
SPORTMONKS_DS = ROOT / "data" / "final_training_dataset_2.parquet"
MODELS_SRC   = ROOT / "models2"   # hyperparams + pruned features kaynak
MODELS_OUT   = ROOT / "models3"   # yeni modeller buraya
MODELS_OUT.mkdir(exist_ok=True, parents=True)

META_FEATURES = ["pred_home_goals", "pred_away_goals", "pred_total_goals"]

_SEP = "=" * 60


# ─── 1. Data ─────────────────────────────────────────────────────────────────

def _load_and_merge() -> pd.DataFrame:
    """Her iki dataseti ortak kolonlar üzerinde birleştir."""
    print(_SEP)
    print("VERI YUKLENIYOR")
    print(_SEP)

    mac = pd.read_parquet(MACKOLIK_DS)
    spk = pd.read_parquet(SPORTMONKS_DS)

    print(f"  Mackolik    : {len(mac):,} satir")
    print(f"  Sportmonks  : {len(spk):,} satir")

    # Ortak kolonlar — sadece feature + target + tarih alınır
    common = list(set(mac.columns) & set(spk.columns))
    df = pd.concat([mac[common], spk[common]], ignore_index=True)

    # Tarihe göre sırala (walk-forward için zorunlu)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Cold-start filtresi
    before = len(df)
    df = df[(df["home_ppg"] > 0) & (df["away_ppg"] > 0)].copy()
    print(f"  Birlesim    : {before:,} → {len(df):,} satir (cold-start filtresi)")

    # Zaman blogu: Temmuz başı = yeni sezon
    df["_time_block"] = df["date"].dt.year * 10 + (df["date"].dt.month >= 7).astype(int)
    return df


def _load_configs() -> tuple[dict, dict]:
    """Hyperparams ve pruned features yükle."""
    with open(MODELS_SRC / "best_hyperparameters.json") as f:
        best_params = json.load(f)
    with open(MODELS_SRC / "pruned_features.json") as f:
        pruned = json.load(f)
    return best_params, pruned


def _filter(df: pd.DataFrame, feats: list[str]) -> list[str]:
    return [c for c in feats if c in df.columns]


# ─── 2. Goals OOF (walk-forward) ─────────────────────────────────────────────

def _goals_params(best: dict) -> tuple[dict, dict]:
    base_home = dict(
        objective="count:poisson",
        n_estimators=1800, max_depth=3, learning_rate=0.075,
        min_child_weight=4, subsample=0.77, colsample_bytree=0.60,
        reg_lambda=0.58, random_state=42, verbosity=0,
        early_stopping_rounds=80,
    )
    base_away = dict(
        objective="count:poisson",
        n_estimators=2400, max_depth=3, learning_rate=0.0067,
        min_child_weight=14, subsample=0.60, colsample_bytree=0.71,
        reg_lambda=3.64, random_state=42, verbosity=0,
        early_stopping_rounds=80,
    )
    if "home_goals_model" in best:
        base_home.update(best["home_goals_model"])
        base_home["objective"] = "count:poisson"
        base_home.setdefault("early_stopping_rounds", 80)
        base_home.setdefault("random_state", 42)
        base_home.setdefault("verbosity", 0)
    if "away_goals_model" in best:
        base_away.update(best["away_goals_model"])
        base_away["objective"] = "count:poisson"
        base_away.setdefault("early_stopping_rounds", 80)
        base_away.setdefault("random_state", 42)
        base_away.setdefault("verbosity", 0)
    return base_home, base_away


def generate_oof_predictions(df: pd.DataFrame, feats: list[str], best: dict) -> pd.DataFrame:
    """Walk-forward OOF: her zaman blogu için önceki bloklarla eğit."""
    print(f"\n{_SEP}")
    print("ADIM 1: Goals OOF Tahminleri (Walk-Forward)")
    print(_SEP)

    hp, ap = _goals_params(best)
    blocks = sorted(df["_time_block"].unique())
    min_train = 4   # en az 4 blok (~2 sezon) eğitim verisi

    df["pred_home_goals"] = np.nan
    df["pred_away_goals"] = np.nan

    for i in range(min_train, len(blocks)):
        train_mask = df["_time_block"].isin(blocks[:i])
        test_mask  = df["_time_block"] == blocks[i]
        tr = df.loc[train_mask]
        te = df.loc[test_mask]
        if len(te) < 10:
            continue

        hm = XGBRegressor(**hp)
        hm.fit(tr[feats], tr["home_goals"],
               eval_set=[(te[feats], te["home_goals"])], verbose=False)
        df.loc[test_mask, "pred_home_goals"] = hm.predict(te[feats])

        am = XGBRegressor(**ap)
        am.fit(tr[feats], tr["away_goals"],
               eval_set=[(te[feats], te["away_goals"])], verbose=False)
        df.loc[test_mask, "pred_away_goals"] = am.predict(te[feats])

        h_mae = mean_absolute_error(te["home_goals"], df.loc[test_mask, "pred_home_goals"])
        a_mae = mean_absolute_error(te["away_goals"], df.loc[test_mask, "pred_away_goals"])
        print(f"  Blok {blocks[i]}: Home MAE={h_mae:.4f} | Away MAE={a_mae:.4f}  (n={len(te):,})")

    df["pred_total_goals"] = df["pred_home_goals"] + df["pred_away_goals"]
    valid = df["pred_home_goals"].notna().sum()
    print(f"\n  OOF satirlari: {valid:,}/{len(df):,} ({valid/len(df)*100:.1f}%)")
    return df


def train_final_goals_models(df: pd.DataFrame, feats: list[str], best: dict) -> None:
    """Tum veri uzerinde final goals modellerini egit."""
    print(f"\n{_SEP}")
    print("ADIM 1b: Final Goals Modelleri (Tam Egitim)")
    print(_SEP)

    hp, ap = _goals_params(best)

    split = int(len(df) * 0.85)
    tr, te = df.iloc[:split], df.iloc[split:]

    hm = XGBRegressor(**hp)
    hm.fit(tr[feats], tr["home_goals"],
           eval_set=[(te[feats], te["home_goals"])], verbose=200)
    joblib.dump(hm, MODELS_OUT / "home_goals_model_xgb.pkl")

    am = XGBRegressor(**ap)
    am.fit(tr[feats], tr["away_goals"],
           eval_set=[(te[feats], te["away_goals"])], verbose=200)
    joblib.dump(am, MODELS_OUT / "away_goals_model_xgb.pkl")

    print(f"\n  Home MAE: {mean_absolute_error(te['home_goals'], hm.predict(te[feats])):.4f}")
    print(f"  Away MAE: {mean_absolute_error(te['away_goals'], am.predict(te[feats])):.4f}")


# ─── 3. Result Model ──────────────────────────────────────────────────────────

def train_result_model(df: pd.DataFrame, base_feats: list[str], best: dict) -> list[str]:
    print(f"\n{_SEP}")
    print("ADIM 2: Stacked Sonuc Modeli")
    print(_SEP)

    stacked = _filter(df, base_feats + META_FEATURES)
    df_v = df.dropna(subset=META_FEATURES).copy()
    print(f"  Features: {len(stacked)}  |  Gecerli satirlar: {len(df_v):,}")

    split = int(len(df_v) * 0.85)
    tr, te = df_v.iloc[:split], df_v.iloc[split:]

    X_tr, y_tr = tr[stacked], tr["target_class"]
    X_te, y_te = te[stacked], te["target_class"]
    weights = compute_sample_weight("balanced", y=y_tr)

    params = dict(
        objective="multi:softprob", num_class=3,
        n_estimators=800, max_depth=5, learning_rate=0.0205,
        gamma=0.639, min_child_weight=3, subsample=0.60,
        colsample_bytree=0.723, reg_alpha=0.017, reg_lambda=2.974,
        eval_metric=["mlogloss", "merror"],
        early_stopping_rounds=100, random_state=42, verbosity=0,
    )
    if "result_model" in best:
        params.update(best["result_model"])
        params["objective"] = "multi:softprob"
        params["num_class"] = 3
        params.setdefault("eval_metric", ["mlogloss", "merror"])
        params.setdefault("early_stopping_rounds", 100)
        params.setdefault("random_state", 42)
        params.setdefault("verbosity", 0)

    model = XGBClassifier(**params)
    model.fit(X_tr, y_tr, sample_weight=weights,
              eval_set=[(X_tr, y_tr), (X_te, y_te)], verbose=200)
    joblib.dump(model, MODELS_OUT / "result_model_xgb.pkl")

    y_proba = model.predict_proba(X_te)
    y_pred  = y_proba.argmax(axis=1)

    print(f"\n  Accuracy : {accuracy_score(y_te, y_pred)*100:.2f}%")
    print(f"  Log-Loss : {log_loss(y_te, y_proba):.4f}")
    print(classification_report(y_te, y_pred, target_names=["Away", "Draw", "Home"]))

    # Draw-bias optimizasyonu
    best_f1, best_bias = 0.0, 0.0
    for bias in np.arange(0.0, 0.12, 0.005):
        adj = y_proba.copy()
        adj[:, 1] += bias
        adj /= adj.sum(axis=1, keepdims=True)
        f1 = f1_score(y_te, adj.argmax(axis=1), average="macro")
        if f1 > best_f1:
            best_f1, best_bias = f1, bias

    print(f"  Draw bias: {best_bias:.3f}  (Macro F1={best_f1:.4f})")

    config = {"draw_bias": float(best_bias), "features": list(stacked),
              "meta_features": META_FEATURES, "stacking": True}
    with open(MODELS_OUT / "result_model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    return list(stacked)


# ─── 4. Over/Under 2.5 ───────────────────────────────────────────────────────

def train_over25_model(df: pd.DataFrame, base_feats: list[str], best: dict) -> list[str]:
    print(f"\n{_SEP}")
    print("ADIM 3: Stacked Over/Under 2.5 Modeli")
    print(_SEP)

    stacked = _filter(df, base_feats + META_FEATURES)
    df_v = df.dropna(subset=META_FEATURES).copy()
    df_v["over25"] = ((df_v["home_goals"] + df_v["away_goals"]) > 2.5).astype(int)
    print(f"  Features: {len(stacked)}  |  Gecerli satirlar: {len(df_v):,}")
    print(f"  Over orani: {df_v['over25'].mean()*100:.1f}%")

    split = int(len(df_v) * 0.85)
    tr, te = df_v.iloc[:split], df_v.iloc[split:]
    X_tr, y_tr = tr[stacked], tr["over25"]
    X_te, y_te = te[stacked], te["over25"]

    params = dict(
        n_estimators=2100, max_depth=3, learning_rate=0.0306,
        min_child_weight=12, subsample=0.783, colsample_bytree=0.580,
        reg_lambda=4.875, scale_pos_weight=1.039,
        eval_metric="logloss", early_stopping_rounds=80,
        random_state=42, verbosity=0,
    )
    if "over25_model" in best:
        params.update(best["over25_model"])
        params.setdefault("eval_metric", "logloss")
        params.setdefault("early_stopping_rounds", 80)
        params.setdefault("random_state", 42)
        params.setdefault("verbosity", 0)

    model = XGBClassifier(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=200)
    joblib.dump(model, MODELS_OUT / "over25_model_xgb.pkl")

    probs = model.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    print(f"\n  Accuracy : {accuracy_score(y_te, preds)*100:.2f}%")
    print(f"  ROC-AUC  : {roc_auc_score(y_te, probs):.4f}")
    print(f"  Over orani — Gercek: {y_te.mean()*100:.1f}%  Tahmin: {preds.mean()*100:.1f}%")

    config = {"features": list(stacked), "meta_features": META_FEATURES, "stacking": True}
    with open(MODELS_OUT / "over25_model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    return list(stacked)


# ─── 5. Save pruned_features.json to models3/ ────────────────────────────────

def _save_pruned(
    goals_feats: list[str],
    result_feats: list[str],
    over_feats: list[str],
    original_pruned: dict,
) -> None:
    # Stacked modeller meta features'ı da içeriyor — base listelerini kaydet
    result_base = [f for f in result_feats if f not in META_FEATURES]
    over_base   = [f for f in over_feats   if f not in META_FEATURES]

    pruned = {
        "result_features": result_base,
        "goals_features":  goals_feats,
        "over_features":   over_base,
        "meta_features":   META_FEATURES,
        "pruning_threshold": original_pruned.get("pruning_threshold", 0.0),
        "original_counts": original_pruned.get("original_counts", {}),
        "pruned_counts": {
            "result": len(result_base),
            "goals":  len(goals_feats),
            "over":   len(over_base),
        },
    }
    with open(MODELS_OUT / "pruned_features.json", "w") as f:
        json.dump(pruned, f, indent=2)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print(_SEP)
    print("BIRLESIK EGITIM PIPELINE  (mackolik 48k + sportmonks 6k)")
    print(_SEP)

    df = _load_and_merge()
    best_params, pruned = _load_configs()

    # Pruned feature listelerini DataFrame'deki kolonlarla filtrele
    goals_feats  = _filter(df, pruned["goals_features"])
    result_feats = _filter(df, pruned["result_features"])
    over_feats   = _filter(df, pruned["over_features"])

    print(f"\n  Goals feats  : {len(goals_feats)}")
    print(f"  Result feats : {len(result_feats)}")
    print(f"  Over feats   : {len(over_feats)}")

    # ADIM 1 — OOF (walk-forward)
    df = generate_oof_predictions(df, goals_feats, best_params)

    # ADIM 1b — Final goals modelleri
    train_final_goals_models(df, goals_feats, best_params)

    # ADIM 2 — Result modeli (stacked)
    result_stacked = train_result_model(df, result_feats, best_params)

    # ADIM 3 — Over/Under modeli (stacked)
    over_stacked = train_over25_model(df, over_feats, best_params)

    # Config dosyalarını kaydet
    _save_pruned(goals_feats, result_stacked, over_stacked, pruned)

    # best_hyperparameters.json da models3/'e kopyala
    with open(MODELS_SRC / "best_hyperparameters.json") as f:
        hyp = json.load(f)
    with open(MODELS_OUT / "best_hyperparameters.json", "w") as f:
        json.dump(hyp, f, indent=2)

    print(f"\n{_SEP}")
    print("EGITIM TAMAMLANDI")
    print(_SEP)
    print(f"  Toplam veri    : {len(df):,} satir")
    print(f"  Goals feats    : {len(goals_feats)}")
    print(f"  Result feats   : {len(result_stacked)} (base + meta)")
    print(f"  Over25 feats   : {len(over_stacked)} (base + meta)")
    print(f"  Modeller       : {MODELS_OUT}/")
    print(_SEP)


if __name__ == "__main__":
    main()
