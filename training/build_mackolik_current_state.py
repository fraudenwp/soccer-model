"""
Mackolik maç geçmişinden API için güncel durum dosyaları üretir.

Çıktılar:
  data/mackolik_current_elo.parquet      → team_id, current_elo
  data/mackolik_all_history.parquet      → home_id, away_id, home_goals, away_goals, date  (H2H için)
  data/mackolik_current_season.parquet   → aynı format, sadece cari sezon  (rolling stats için)

Çalıştır: python -m training.build_mackolik_current_state
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT        = Path(__file__).resolve().parents[1]
INPUT       = ROOT / "data" / "mackolik_all_seasons.parquet"
TEAMS_JSON  = ROOT / "data" / "mackolik_teams.json"
OUT_ELO     = ROOT / "data" / "mackolik_current_elo.parquet"
OUT_HISTORY = ROOT / "data" / "mackolik_all_history.parquet"
OUT_SEASON  = ROOT / "data" / "mackolik_current_season.parquet"

# Cari sezon başlangıcı (Temmuz 2025)
CURRENT_SEASON_START = pd.Timestamp("2025-07-01", tz="UTC")

# ELO sabitleri (build_mackolik_dataset.py ile aynı)
K_BASE        = 20
HOME_ADV      = 200
BASE_RATING   = 1500
REVERT_FACTOR = 0.25


# ─── ELO helpers ──────────────────────────────────────────────────────────────

def _expected(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def _k_factor(goal_diff: int) -> float:
    if goal_diff <= 1: return 20.0
    if goal_diff == 2: return 30.0
    return 20.0 * (1.75 + (goal_diff - 3) * 0.1)


# ─── 1. Load & clean mackolik data ────────────────────────────────────────────

def load_and_clean() -> pd.DataFrame:
    print(f"Yükleniyor: {INPUT}")
    df = pd.read_parquet(INPUT)
    print(f"  Ham kayıt: {len(df):,}")

    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])

    # Sadece geçmiş maçlar
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["date"] < now].copy()

    # Skor parse
    parsed = df["score"].str.extract(r"(\d+)\s*-\s*(\d+)")
    df["home_goals"] = pd.to_numeric(parsed[0], errors="coerce").astype("Int64")
    df["away_goals"] = pd.to_numeric(parsed[1], errors="coerce").astype("Int64")
    df = df.dropna(subset=["home_goals", "away_goals"]).copy()
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # Sezon tespiti
    df["_season"] = df["date"].apply(lambda d: d.year if d.month >= 7 else d.year - 1)

    df = df.sort_values("date").reset_index(drop=True)
    print(f"  Temiz maç: {len(df):,}  ({df['date'].min().date()} → {df['date'].max().date()})")
    return df


# ─── 2. Map team names → IDs ──────────────────────────────────────────────────

def build_name_to_id(teams_json: Path) -> dict[str, int]:
    with open(teams_json, encoding="utf-8") as f:
        teams = json.load(f)
    return {t["name"]: t["id"] for t in teams}


# ─── 3. Replay ELO ────────────────────────────────────────────────────────────

def compute_elo(df: pd.DataFrame, name_to_id: dict[str, int]) -> dict[int, float]:
    """Tüm geçmişi tekrar oynat, her takımın son ELO'sunu döndür."""
    elos: dict[int, float] = {}
    prev_season: dict[int, int] = {}  # takım → son görülen sezon

    for _, row in df.iterrows():
        home_name = row["team1"]
        away_name = row["team2"]

        if home_name not in name_to_id or away_name not in name_to_id:
            continue

        h_id = name_to_id[home_name]
        a_id = name_to_id[away_name]
        season = row["_season"]

        # Sezon başı ELO reversion
        for tid in (h_id, a_id):
            if tid not in elos:
                elos[tid] = BASE_RATING
            if prev_season.get(tid) != season:
                elos[tid] = elos[tid] * (1 - REVERT_FACTOR) + BASE_RATING * REVERT_FACTOR
            prev_season[tid] = season

        h_elo = elos[h_id] + HOME_ADV
        a_elo = elos[a_id]
        h_exp = _expected(h_elo, a_elo)
        a_exp = 1.0 - h_exp

        hg, ag = row["home_goals"], row["away_goals"]
        h_score = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        a_score = 1.0 - h_score

        k = _k_factor(abs(hg - ag))
        elos[h_id] += k * (h_score - h_exp)
        elos[a_id] += k * (a_score - a_exp)

    return elos


# ─── 4. Build sportmonks-compatible parquet rows ──────────────────────────────

def build_match_rows(df: pd.DataFrame, name_to_id: dict[str, int]) -> pd.DataFrame:
    """Mackolik maçlarını sportmonks seasonal parquet formatına çevir."""
    rows = []
    for _, row in df.iterrows():
        h_name = row["team1"]
        a_name = row["team2"]
        if h_name not in name_to_id or a_name not in name_to_id:
            continue
        # Sportmonks date formatı: "2025-08-05 17-00-00" (kolon yerine tire)
        date_str = row["date"].strftime("%Y-%m-%d %H-%M-%S")
        rows.append({
            "home_id":    name_to_id[h_name],
            "away_id":    name_to_id[a_name],
            "home_goals": row["home_goals"],
            "away_goals": row["away_goals"],
            "date":       date_str,
        })
    return pd.DataFrame(rows)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("MACKOLIK CURRENT STATE BUILD")
    print("=" * 60)

    df = load_and_clean()
    name_to_id = build_name_to_id(TEAMS_JSON)
    print(f"  Team mapping: {len(name_to_id)} takım")

    # Kaç takım maç datasında map edilebildi?
    mapped = (df["team1"].isin(name_to_id)) & (df["team2"].isin(name_to_id))
    print(f"  Map edilebilen maç: {mapped.sum():,} / {len(df):,}")
    df = df[mapped].copy()

    # ── ELO ──────────────────────────────────────────────────────────────────
    print("\nELO hesaplanıyor (tüm geçmiş)...")
    elos = compute_elo(df, name_to_id)
    elo_df = pd.DataFrame([
        {"team_id": tid, "current_elo": elo}
        for tid, elo in elos.items()
    ])
    elo_df.to_parquet(OUT_ELO, index=False)
    print(f"  {len(elo_df)} takımın ELO'su kaydedildi → {OUT_ELO}")
    print(f"  ELO aralığı: {elo_df['current_elo'].min():.0f} – {elo_df['current_elo'].max():.0f}")

    # ── Tüm geçmiş (H2H için) ────────────────────────────────────────────────
    print("\nTüm geçmiş maç dataseti oluşturuluyor...")
    all_history = build_match_rows(df, name_to_id)
    all_history.to_parquet(OUT_HISTORY, index=False)
    print(f"  {len(all_history):,} maç kaydedildi → {OUT_HISTORY}")

    # ── Cari sezon (rolling stats için) ─────────────────────────────────────
    print(f"\nCari sezon: {CURRENT_SEASON_START.date()} sonrası maçlar...")
    df_cur = df[df["date"] >= CURRENT_SEASON_START].copy()
    print(f"  {len(df_cur):,} maç")

    cur_season = build_match_rows(df_cur, name_to_id)
    cur_season.to_parquet(OUT_SEASON, index=False)
    print(f"  Kaydedildi → {OUT_SEASON}")

    # ── Özet ─────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TAMAMLANDI")
    print("=" * 60)
    print(f"  mackolik_current_elo.parquet    : {len(elo_df)} takım")
    print(f"  mackolik_all_history.parquet    : {len(all_history):,} maç  (H2H için)")
    print(f"  mackolik_current_season.parquet : {len(cur_season):,} maç  (rolling stats için)")


if __name__ == "__main__":
    main()
