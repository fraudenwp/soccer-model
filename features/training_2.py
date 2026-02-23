import pandas as pd
import numpy as np
from scipy.stats import poisson as poisson_dist

# --- AYARLAR ---
FIXTURES_PATH = "data/sportmonks/seasons_merged.parquet"
ELO_PATH = "data/elo_updated.parquet"
OUTPUT_PATH = "data/final_training_dataset_2.parquet"

# --- 1. VERİ YÜKLEME ---
df_matches = pd.read_parquet(FIXTURES_PATH)
df_elo = pd.read_parquet(ELO_PATH)

# --- 2. ÖN HAZIRLIK ---
# Elo verilerini birleştir
df = df_matches.merge(df_elo[["fixture_id", "home_elo_before", "away_elo_before"]], 
                      on="fixture_id", how="left")

# Elo Farkı
df["elo_diff"] = df["home_elo_before"] - df["away_elo_before"]

# KRİTİK: Merge sonrası sıralama bozulmuş olabilir.
# Veriler zaten tarih sıralı olsa da merge bunu bozabilir.
df["date"] = pd.to_datetime(df["date"], format="mixed")
df = df.sort_values(["season_id", "date"]).reset_index(drop=True)

# --- 3. ROLLING STANDINGS & FORM (PUAN DURUMU SİMÜLASYONU) ---
rolling_records = []

# H2H hafızası - SEZONLAR ARASI yaşar (sıfırlanmaz!)
h2h_history = {}  # {(min_id, max_id): [{'home': X, 'away': Y, 'hg': 2, 'ag': 1}, ...]}
H2H_WINDOW = 10

def get_h2h_key(team_a, team_b):
    """Sıralı key oluştur - hangi takım ev sahibi olursa olsun aynı key."""
    return (min(team_a, team_b), max(team_a, team_b))

def compute_h2h_features(home, away, h2h_history):
    """Maç öncesi H2H istatistiklerini hesapla."""
    key = get_h2h_key(home, away)
    matches = h2h_history.get(key, [])

    if not matches:
        return {
            "h2h_matches": 0,
            "h2h_home_wins": 0,
            "h2h_away_wins": 0,
            "h2h_draws": 0,
            "h2h_home_win_rate": 0.0,
            "h2h_draw_rate": 0.0,
            "h2h_home_goals_avg": 0.0,
            "h2h_away_goals_avg": 0.0,
        }

    n = len(matches)
    home_wins = 0
    away_wins = 0
    draws = 0
    home_goals_total = 0
    away_goals_total = 0

    for m in matches:
        if m['home'] == home:
            hg, ag = m['hg'], m['ag']
            home_goals_total += hg
            away_goals_total += ag
        else:
            hg, ag = m['ag'], m['hg']
            home_goals_total += hg
            away_goals_total += ag

        if hg > ag:
            home_wins += 1
        elif hg < ag:
            away_wins += 1
        else:
            draws += 1

    return {
        "h2h_matches": n,
        "h2h_home_wins": home_wins,
        "h2h_away_wins": away_wins,
        "h2h_draws": draws,
        "h2h_home_win_rate": home_wins / n,
        "h2h_draw_rate": draws / n,
        "h2h_home_goals_avg": home_goals_total / n,
        "h2h_away_goals_avg": away_goals_total / n,
    }

# Her sezonu kendi içinde işliyoruz (Puanlar sezon başı sıfırlanır)
for season_id, season_df in df.groupby("season_id"):
    
    # Takım İstatistik Hafızası
    team_stats = {}

    for index, row in season_df.iterrows():
        home = row.home_id
        away = row.away_id
        
        if pd.isna(row.home_goals) or pd.isna(row.away_goals):
            continue

        # Takımları hafızada başlat
        for t in [home, away]:
            if t not in team_stats:
                team_stats[t] = {
                    'points': 0,
                    'goals_scored': 0,
                    'goals_conceded': 0,
                    'played': 0,
                    'last_5_points': [],
                    'draw_count': 0,
                    'clean_sheets': 0,
                    'goals_scored_last5': [],
                    'goals_conceded_last5': [],
                    # --- Phase 2: Venue-specific stats ---
                    'home_played': 0,
                    'home_points': 0,
                    'home_goals_scored': 0,
                    'home_goals_conceded': 0,
                    'away_played': 0,
                    'away_points': 0,
                    'away_goals_scored': 0,
                    'away_goals_conceded': 0,
                    # --- Phase 2: Fixture congestion ---
                    'last_match_date': None,
                }
        
        # --- A) MAÇ ÖNCESİ DURUMU KAYDET (SNAPSHOT) ---
        hs = team_stats[home]
        aws = team_stats[away]

        h_last5 = hs['last_5_points']
        a_last5 = aws['last_5_points']

        h_played = max(hs['played'], 1)
        a_played = max(aws['played'], 1)

        # --- Phase 2: Venue-specific PPG/GD ---
        h_home_played = max(hs['home_played'], 1)
        a_away_played = max(aws['away_played'], 1)
        
        home_home_ppg = hs['home_points'] / h_home_played
        home_home_gd = (hs['home_goals_scored'] - hs['home_goals_conceded']) / h_home_played
        home_home_gpg = hs['home_goals_scored'] / h_home_played
        home_home_cpg = hs['home_goals_conceded'] / h_home_played
        
        away_away_ppg = aws['away_points'] / a_away_played
        away_away_gd = (aws['away_goals_scored'] - aws['away_goals_conceded']) / a_away_played
        away_away_gpg = aws['away_goals_scored'] / a_away_played
        away_away_cpg = aws['away_goals_conceded'] / a_away_played

        # --- Phase 2: Fixture congestion ---
        match_date = row['date']
        if hs['last_match_date'] is not None:
            home_days_rest = (match_date - hs['last_match_date']).days
        else:
            home_days_rest = 14  # Default: 2 hafta (sezon başı)
        
        if aws['last_match_date'] is not None:
            away_days_rest = (match_date - aws['last_match_date']).days
        else:
            away_days_rest = 14

        # ─── Poisson Feature'ları (maç öncesi durum) ───
        league_avg_home = 1.4
        league_avg_away = 1.1

        if hs['played'] >= 3:
            h_attack = hs['goals_scored'] / h_played
            h_defence = hs['goals_conceded'] / h_played
        else:
            h_attack = league_avg_home
            h_defence = league_avg_away

        if aws['played'] >= 3:
            a_attack = aws['goals_scored'] / a_played
            a_defence = aws['goals_conceded'] / a_played
        else:
            a_attack = league_avg_away
            a_defence = league_avg_home

        exp_home = max((h_attack + a_defence) / 2, 0.1)
        exp_away = max((a_attack + h_defence) / 2, 0.1)

        pois_home_p0 = poisson_dist.pmf(0, exp_home)
        pois_home_p1 = poisson_dist.pmf(1, exp_home)
        pois_away_p0 = poisson_dist.pmf(0, exp_away)
        pois_away_p1 = poisson_dist.pmf(1, exp_away)

        max_g = 7
        draw_prob = sum(poisson_dist.pmf(g, exp_home) * poisson_dist.pmf(g, exp_away) for g in range(max_g))
        expected_total = exp_home + exp_away

        # H2H features (sezonlar arası)
        h2h_feats = compute_h2h_features(home, away, h2h_history)

        rolling_records.append({
            "fixture_id": row.fixture_id,
            # H2H Verileri
            **h2h_feats,
            # Ev Sahibi Verileri
            "home_points_pre": hs['points'],
            "home_goal_diff_pre": hs['goals_scored'] - hs['goals_conceded'],
            "home_played_pre": hs['played'],
            "home_form_last5": sum(h_last5),
            "home_form_last3": sum(h_last5[-3:]) if len(h_last5) >= 3 else sum(h_last5),
            "home_form_last2": sum(h_last5[-2:]) if len(h_last5) >= 2 else sum(h_last5),
            "home_consistency": float(np.std(h_last5)) if len(h_last5) >= 2 else 0.0,
            "home_draw_rate": hs['draw_count'] / h_played,
            "home_clean_sheets": hs['clean_sheets'],
            "home_goals_per_game": hs['goals_scored'] / h_played,
            "home_conceded_per_game": hs['goals_conceded'] / h_played,
            "home_avg_goals_last5": float(np.mean(hs['goals_scored_last5'])) if hs['goals_scored_last5'] else 0.0,
            "home_avg_conceded_last5": float(np.mean(hs['goals_conceded_last5'])) if hs['goals_conceded_last5'] else 0.0,
            # Deplasman Verileri
            "away_points_pre": aws['points'],
            "away_goal_diff_pre": aws['goals_scored'] - aws['goals_conceded'],
            "away_played_pre": aws['played'],
            "away_form_last5": sum(a_last5),
            "away_form_last3": sum(a_last5[-3:]) if len(a_last5) >= 3 else sum(a_last5),
            "away_form_last2": sum(a_last5[-2:]) if len(a_last5) >= 2 else sum(a_last5),
            "away_consistency": float(np.std(a_last5)) if len(a_last5) >= 2 else 0.0,
            "away_draw_rate": aws['draw_count'] / a_played,
            "away_clean_sheets": aws['clean_sheets'],
            "away_goals_per_game": aws['goals_scored'] / a_played,
            "away_conceded_per_game": aws['goals_conceded'] / a_played,
            "away_avg_goals_last5": float(np.mean(aws['goals_scored_last5'])) if aws['goals_scored_last5'] else 0.0,
            "away_avg_conceded_last5": float(np.mean(aws['goals_conceded_last5'])) if aws['goals_conceded_last5'] else 0.0,
            # Poisson feature'lar
            "pois_home_p0": pois_home_p0,
            "pois_away_p0": pois_away_p0,
            "pois_home_p1": pois_home_p1,
            "pois_away_p1": pois_away_p1,
            "pois_draw_prob": draw_prob,
            "expected_total_goals": expected_total,
            # --- Phase 2: Venue-specific ---
            "home_home_ppg": home_home_ppg,
            "home_home_gd_per_game": home_home_gd,
            "home_home_goals_per_game": home_home_gpg,
            "home_home_conceded_per_game": home_home_cpg,
            "away_away_ppg": away_away_ppg,
            "away_away_gd_per_game": away_away_gd,
            "away_away_goals_per_game": away_away_gpg,
            "away_away_conceded_per_game": away_away_cpg,
            # --- Phase 2: Fixture congestion ---
            "home_days_rest": home_days_rest,
            "away_days_rest": away_days_rest,
        })
        
        # --- B) MAÇ SONRASI GÜNCELLEME (UPDATE) ---
        hg = row.home_goals
        ag = row.away_goals
        
        # Oynanan maç sayısı
        team_stats[home]['played'] += 1
        team_stats[away]['played'] += 1
        
        # Goller
        team_stats[home]['goals_scored'] += hg
        team_stats[home]['goals_conceded'] += ag
        team_stats[away]['goals_scored'] += ag
        team_stats[away]['goals_conceded'] += hg
        
        # Puanlar ve Form Kuyruğu
        h_points_match = 0
        a_points_match = 0
        
        if hg > ag:   # Ev Sahibi Kazandı
            h_points_match = 3
        elif hg < ag: # Deplasman Kazandı
            a_points_match = 3
        else:         # Beraberlik
            h_points_match = 1
            a_points_match = 1
            
        # Puanları ekle
        team_stats[home]['points'] += h_points_match
        team_stats[away]['points'] += a_points_match

        # --- Phase 2: Venue-specific update ---
        team_stats[home]['home_played'] += 1
        team_stats[home]['home_points'] += h_points_match
        team_stats[home]['home_goals_scored'] += hg
        team_stats[home]['home_goals_conceded'] += ag
        
        team_stats[away]['away_played'] += 1
        team_stats[away]['away_points'] += a_points_match
        team_stats[away]['away_goals_scored'] += ag
        team_stats[away]['away_goals_conceded'] += hg

        # --- Phase 2: Update last match date ---
        team_stats[home]['last_match_date'] = match_date
        team_stats[away]['last_match_date'] = match_date

        # Beraberlik sayacı
        if hg == ag:
            team_stats[home]['draw_count'] += 1
            team_stats[away]['draw_count'] += 1

        # Clean sheet
        if ag == 0:
            team_stats[home]['clean_sheets'] += 1
        if hg == 0:
            team_stats[away]['clean_sheets'] += 1

        # Form listesini güncelle (Sadece son 5 maç kalsın)
        team_stats[home]['last_5_points'].append(h_points_match)
        team_stats[away]['last_5_points'].append(a_points_match)

        if len(team_stats[home]['last_5_points']) > 5: team_stats[home]['last_5_points'].pop(0)
        if len(team_stats[away]['last_5_points']) > 5: team_stats[away]['last_5_points'].pop(0)

        # Son 5 maç gol istatistikleri
        team_stats[home]['goals_scored_last5'].append(hg)
        team_stats[home]['goals_conceded_last5'].append(ag)
        team_stats[away]['goals_scored_last5'].append(ag)
        team_stats[away]['goals_conceded_last5'].append(hg)

        if len(team_stats[home]['goals_scored_last5']) > 5: team_stats[home]['goals_scored_last5'].pop(0)
        if len(team_stats[home]['goals_conceded_last5']) > 5: team_stats[home]['goals_conceded_last5'].pop(0)
        if len(team_stats[away]['goals_scored_last5']) > 5: team_stats[away]['goals_scored_last5'].pop(0)
        if len(team_stats[away]['goals_conceded_last5']) > 5: team_stats[away]['goals_conceded_last5'].pop(0)

        # H2H güncelle (sezonlar arası - loop dışındaki dict)
        h2h_key = get_h2h_key(home, away)
        if h2h_key not in h2h_history:
            h2h_history[h2h_key] = []
        h2h_history[h2h_key].append({'home': home, 'away': away, 'hg': hg, 'ag': ag})
        if len(h2h_history[h2h_key]) > H2H_WINDOW:
            h2h_history[h2h_key].pop(0)


# Hesaplanan verileri DataFrame yap
df_roll = pd.DataFrame(rolling_records)

# Ana tabloya birleştir
df = df.merge(df_roll, on="fixture_id", how="inner") # Inner join: Sadece hesaplayabildiğimiz maçlar kalsın

# --- 4. FEATURE ENGINEERING (ORANSAL VERİLER) ---
# Ham puan yerine "Maç Başına Puan" (PPG) daha değerlidir.
# .replace(0, 1) sıfıra bölünme hatasını önler (Ligin ilk haftası için)

# Home
df["home_ppg"] = df["home_points_pre"] / df["home_played_pre"].replace(0, 1)
df["home_gd_per_game"] = df["home_goal_diff_pre"] / df["home_played_pre"].replace(0, 1)

# Away
df["away_ppg"] = df["away_points_pre"] / df["away_played_pre"].replace(0, 1)
df["away_gd_per_game"] = df["away_goal_diff_pre"] / df["away_played_pre"].replace(0, 1)

# --- 4b. TÜRETILMIŞ FEATURE'LAR ---
# PPG farkı (elo_diff gibi ama form bazlı)
df["ppg_diff"] = df["home_ppg"] - df["away_ppg"]

# ELO farkının mutlak değeri (yakın = beraberlik sinyali)
df["elo_diff_abs"] = df["elo_diff"].abs()

# Toplam beraberlik oranı (iki takımın ortalama draw rate'i)
df["combined_draw_rate"] = (df["home_draw_rate"] + df["away_draw_rate"]) / 2

# --- Phase 2: Venue PPG farkı ---
df["venue_ppg_diff"] = df["home_home_ppg"] - df["away_away_ppg"]

# --- Phase 2: Dinlenme farkı ---
df["rest_diff"] = df["home_days_rest"] - df["away_days_rest"]

# --- 5. TARGET (HEDEF DEĞİŞKEN) ---
# XGBoost/LGBM Sınıflandırma için standart format: 0, 1, 2
# 0: Away Win
# 1: Draw
# 2: Home Win

conditions = [
    (df['home_goals'] > df['away_goals']), # Home Win
    (df['home_goals'] == df['away_goals']), # Draw
    (df['home_goals'] < df['away_goals'])  # Away Win
]
choices = [2, 1, 0]

df['target_class'] = np.select(conditions, choices, default=np.nan)

# --- 6. TEMİZLİK VE KAYIT ---

# Henüz Elo'su oluşmamış (yeni çıkan takımların ilk maçı) veya verisi eksik satırları at
df = df.dropna(subset=["home_elo_before", "away_elo_before", "target_class"])

# Target int olmalı
df['target_class'] = df['target_class'].astype(int)

# İstenmeyen sezonu filtrele
df = df[df["season_id"] != 2150]

# Gereksiz sütunları temizle (Opsiyonel ama dosya boyutunu düşürür)
cols_to_keep = [
    "fixture_id", "season_id", "date", "home_id", "away_id",
    "home_goals", "away_goals",
    "home_elo_before", "away_elo_before", "elo_diff", "elo_diff_abs",
    # H2H
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    "home_ppg", "away_ppg", "ppg_diff",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    "home_clean_sheets", "away_clean_sheets",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    # --- Phase 2: Venue-specific ---
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    # --- Phase 2: Fixture congestion ---
    "home_days_rest", "away_days_rest", "rest_diff",
    "target_class"
]
# Eğer tüm sütunlar kalsın istiyorsanız alttaki satırı silin
df = df[cols_to_keep]

print(f"Dataset hazır. Satır sayısı: {len(df)}")
print(f"Feature sayısı: {len(cols_to_keep) - 8}")  # fixture_id, season_id, date, teams, goals, target çıkar (8 non-feature col)
print(f"Sınıf dağılımı:\n{df['target_class'].value_counts().sort_index()}")
print(df.head())

df.to_parquet(OUTPUT_PATH, index=False)