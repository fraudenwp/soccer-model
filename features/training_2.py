import pandas as pd
import numpy as np

# --- AYARLAR ---
FIXTURES_PATH = r"data\sportmonks\seasons_merged.parquet"
ELO_PATH = r"data\elo_updated.parquet"
OUTPUT_PATH = "data/final_training_dataset_2.parquet"

# --- 1. VERİ YÜKLEME ---
df_matches = pd.read_parquet(FIXTURES_PATH)
df_elo = pd.read_parquet(ELO_PATH)

# Standings dosyasını yüklemeye gerek yok, çünkü puan durumunu 
# maç maç (point-in-time) kendimiz hesaplayacağız.

# --- 2. ÖN HAZIRLIK ---
# Tarih formatını garantiye al
# df_matches["date"] = pd.to_datetime(df_matches["date"])


# Elo verilerini birleştir
# Not: Elo dosyasındaki fixture_id ile matches dosyasındakinin eşleştiğinden emin olun
df = df_matches.merge(df_elo[["fixture_id", "home_elo_before", "away_elo_before"]], 
                      on="fixture_id", how="left")

# Elo Farkı (En güçlü featurelardan biri)
df["elo_diff"] = df["home_elo_before"] - df["away_elo_before"]

# KRİTİK ADIM: Maçları tarih sırasına dizmeliyiz.
# Aksi takdirde puan durumu hesaplaması "geleceği" görür.
# df = df.sort_values(["season_id", "date"]).reset_index(drop=True)

# --- 3. ROLLING STANDINGS & FORM (PUAN DURUMU SİMÜLASYONU) ---
rolling_records = []

# Her sezonu kendi içinde işliyoruz (Puanlar sezon başı sıfırlanır)
for season_id, season_df in df.groupby("season_id"):
    
    # Takım İstatistik Hafızası
    team_stats = {} 
    # Yapı: {team_id: {'points': 0, 'goals_scored': 0, 'goals_conceded': 0, 'played': 0, 'last_5_results': []}}

    for index, row in season_df.iterrows():
        home = row.home_id
        away = row.away_id
        
        # Eğer maç henüz oynanmamışsa (Skor NaN ise) istatistik güncellenmez ama
        # o anki puan durumu yine de kaydedilir (Tahmin yapmak için).
        # Ancak eğitim verisi oluştururken skoru olmayan maçları atlamak isteyebilirsiniz.
        # Burada skoru NaN olanları pas geçiyoruz (veya ilerde filtreleyeceğiz).
        if pd.isna(row.home_goals) or pd.isna(row.away_goals):
            continue

        # Takımları hafızada başlat (Yoksa sıfırla ekle)
        for t in [home, away]:
            if t not in team_stats:
                team_stats[t] = {
                    'points': 0, 
                    'goals_scored': 0, 
                    'goals_conceded': 0, 
                    'played': 0,
                    'last_5_points': [] # Form takibi için
                }
        
        # --- A) MAÇ ÖNCESİ DURUMU KAYDET (SNAPSHOT) ---
        # Model bu verileri görecek.
        
        # Son 5 maç puanı hesapla (Form)
        h_last_5 = sum(team_stats[home]['last_5_points'])
        a_last_5 = sum(team_stats[away]['last_5_points'])
        
        rolling_records.append({
            "fixture_id": row.fixture_id,
            # Ev Sahibi Verileri
            "home_points_pre": team_stats[home]['points'],
            "home_goal_diff_pre": team_stats[home]['goals_scored'] - team_stats[home]['goals_conceded'],
            "home_played_pre": team_stats[home]['played'],
            "home_form_last5": h_last_5,
            # Deplasman Verileri
            "away_points_pre": team_stats[away]['points'],
            "away_goal_diff_pre": team_stats[away]['goals_scored'] - team_stats[away]['goals_conceded'],
            "away_played_pre": team_stats[away]['played'],
            "away_form_last5": a_last_5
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
        
        # Form listesini güncelle (Sadece son 5 maç kalsın)
        team_stats[home]['last_5_points'].append(h_points_match)
        team_stats[away]['last_5_points'].append(a_points_match)
        
        if len(team_stats[home]['last_5_points']) > 5: team_stats[home]['last_5_points'].pop(0)
        if len(team_stats[away]['last_5_points']) > 5: team_stats[away]['last_5_points'].pop(0)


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
    "home_elo_before", "away_elo_before", "elo_diff",
    "home_ppg", "away_ppg", 
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "target_class"
]
# Eğer tüm sütunlar kalsın istiyorsanız alttaki satırı silin
df = df[cols_to_keep]

print(f"Dataset hazır. Satır sayısı: {len(df)}")
print(df.head())

df.to_parquet(OUTPUT_PATH, index=False)