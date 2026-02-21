import pandas as pd
import json

# 1. VERİLERİ YÜKLE
df = pd.read_parquet("data/final_training_dataset.parquet")
# ELO verilerini daha önce kaydetmiştik, onu da yükleyelim
with open('data/current_team_elos.json', 'r') as f: # -------------- burayı düzenle
    current_elos = json.load(f)

# 2. HER TAKIMIN SON MAÇINI BUL
# Tarihe göre sıralı olduğu için 'last' bize son durumu verir.
# Hem ev sahibi hem deplasman olarak oynadığı son maçı bulup, hangisi daha güncelse onu alacağız.

team_stats = {}
all_teams = set(df['home_id'].unique()) | set(df['away_id'].unique())

print("📊 Takımların son form durumları çıkarılıyor...")

for team_id in all_teams:
    # Bu takımın oynadığı tüm maçlar
    team_matches = df[(df['home_id'] == team_id) | (df['away_id'] == team_id)]
    
    if len(team_matches) == 0:
        continue
        
    # En son oynadığı maç
    last_match = team_matches.iloc[-1]
    
    stats = {}
    
    # ELO'yu json dosyasından alıyoruz (En günceli orada)
    stats['elo'] = current_elos.get(str(team_id), 1500)
    
    # Diğer istatistikleri son maçtan çekiyoruz
    if last_match['home_id'] == team_id:
        # Ev sahibi olarak oynamış
        stats['ppg'] = last_match['home_ppg']
        stats['gd_per_game'] = last_match['home_gd_per_game']
        stats['form'] = last_match['home_form_last5']
    else:
        # Deplasman olarak oynamış
        stats['ppg'] = last_match['away_ppg']
        stats['gd_per_game'] = last_match['away_gd_per_game']
        stats['form'] = last_match['away_form_last5']
        
    team_stats[str(team_id)] = stats

# 3. KAYDET
with open('latest_team_stats.json', 'w') as f:
    json.dump(team_stats, f, indent=4)

print(f"✅ {len(team_stats)} takımın güncel istatistikleri 'latest_team_stats.json' dosyasına kaydedildi.")