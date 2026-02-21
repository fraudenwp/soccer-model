import pandas as pd
import numpy as np
import json, os
from pathlib import Path

# ─── Paths (relative to features/ directory) ───
PATH = Path(__file__).parent.parent / "data" / "sportmonks" / "seasonal_processed"
INITIAL_ELO_PATH = Path(__file__).parent.parent / "data" / "initial_elo.parquet"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "elo_updated.parquet"

SEASON_FILES = sorted([f for f in os.listdir(PATH) if f.endswith("parquet")])
SEASON_FILES = SEASON_FILES[1:]  # skip first season, used in initial elo calculation

# ─── Parameters ───
K_BASE = 20
HOME_ADV = 200
BASE_RATING = 1500
SEASON_REVERT_FACTOR = 0.25  # Sezon başında ortalamaya çekme oranı


def dynamic_k(goal_diff: int) -> float:
    """Gol farkına bağlı dinamik K-faktörü.
    Büyük farkla kazanılan maçlar daha fazla ELO değişimi yaratır."""
    if goal_diff <= 1:
        return K_BASE
    elif goal_diff == 2:
        return K_BASE * 1.5
    else:
        return K_BASE * (1.75 + (goal_diff - 3) * 0.1)


def expected_score(elo_a, elo_b):
    """Beklenen skor hesabı (logistic curve)."""
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))


def actual_score(goals_a, goals_b):
    """Maç sonucuna göre gerçek skor (1.0, 0.5, 0.0)."""
    if goals_a > goals_b:
        return 1.0, 0.0
    elif goals_a < goals_b:
        return 0.0, 1.0
    else:
        return 0.5, 0.5


def season_start_revert(elo: float) -> float:
    """Sezon başında ELO'yu ortalamaya doğru çek (mean reversion).
    ELO_new = ELO_prev * (1 - factor) + BASE * factor"""
    return elo * (1 - SEASON_REVERT_FACTOR) + BASE_RATING * SEASON_REVERT_FACTOR


def process_season(df_matches, elo_dict, is_first=False):
    """Bir sezondaki tüm maçları işle ve ELO güncelle."""
    records = []

    for _, row in df_matches.iterrows():
        h, a = row.home_id, row.away_id

        # Yeni takım kontrolü (lige yeni çıkanlar)
        elo_h = elo_dict.get(h, BASE_RATING - 100)
        elo_a = elo_dict.get(a, BASE_RATING - 100)

        # Maç öncesi ELO'yu kaydet
        records.append({
            "season_id": row.season_id,
            "fixture_id": row.fixture_id,
            "home_id": h,
            "away_id": a,
            "home_elo_before": elo_h,
            "away_elo_before": elo_a,
        })

        # Sonuç yoksa (maç oynanmamış) güncelleme yapma
        if pd.isna(row.home_goals) or pd.isna(row.away_goals):
            continue

        hg = int(row.home_goals)
        ag = int(row.away_goals)
        goal_diff = abs(hg - ag)

        exp_h = expected_score(elo_h + HOME_ADV, elo_a)
        exp_a = 1 - exp_h

        act_h, act_a = actual_score(hg, ag)

        # Dinamik K-faktörü
        k = dynamic_k(goal_diff)

        elo_dict[h] = elo_h + k * (act_h - exp_h)
        elo_dict[a] = elo_a + k * (act_a - exp_a)

    return elo_dict, records


# ─── Ana akış ───
df_initial = pd.read_parquet(INITIAL_ELO_PATH)
elo_current = dict(zip(df_initial.participant_id, df_initial.initial_elo))

all_records = []

for i, season in enumerate(SEASON_FILES):
    # Sezon başında ELO'ları ortalamaya çek (ilk sezon hariç)
    if i > 0:
        for team_id in list(elo_current.keys()):
            elo_current[team_id] = season_start_revert(elo_current[team_id])

    file_path = os.path.join(PATH, season)
    df_season = pd.read_parquet(file_path)

    elo_current, season_records = process_season(df_season, elo_current, is_first=(i == 0))
    all_records.extend(season_records)

df_match_elo = pd.DataFrame(all_records)
df_match_elo.to_parquet(str(OUTPUT_PATH), index=False)

print(f"ELO güncellendi: {len(df_match_elo)} maç, {len(elo_current)} takım")
print(f"  Dinamik K: Evet (gol farkına bağlı)")
print(f"  Sezon başı reversion: {SEASON_REVERT_FACTOR:.0%}")
print(f"  Yeni takım başlangıç: {BASE_RATING - 100}")