from pathlib import Path

# ─── Dizinler ───
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
SPORTMONKS_DIR = DATA_DIR / "sportmonks"
FIXTURES_RAW_DIR = SPORTMONKS_DIR / "fixtures_raw"
STANDINGS_RAW_DIR = SPORTMONKS_DIR / "standings_raw"
SEASONAL_PROCESSED_DIR = SPORTMONKS_DIR / "seasonal_processed"
FORM_DIR = DATA_DIR / "form"

# ─── Veri dosyaları ───
SEASONS_MERGED_PATH = SPORTMONKS_DIR / "seasons_merged.parquet"
STANDINGS_PATH = SPORTMONKS_DIR / "standings.parquet"
INITIAL_ELO_PATH = DATA_DIR / "initial_elo.parquet"
ELO_UPDATED_PATH = DATA_DIR / "elo_updated.parquet"
CURRENT_ELO_PATH = DATA_DIR / "current_elo.parquet"
TRAINING_DATASET_1_PATH = DATA_DIR / "final_training_dataset_1.parquet"
TRAINING_DATASET_2_PATH = DATA_DIR / "final_training_dataset_2.parquet"
FINAL_TRAINING_PATH = DATA_DIR / "final_training_dataset.parquet"
RECENT_FORM_PATH = FORM_DIR / "recent_form.parquet"

# ─── Model dizinleri ───
MODELS1_DIR = ROOT_DIR / "models1"
MODELS2_DIR = ROOT_DIR / "models2"

# ─── ELO parametreleri ───
ELO_K_BASE = 20
ELO_HOME_ADV = 200
ELO_BASE_RATING = 1500
ELO_SEASON_REVERT = 0.25  # %25 ortalamaya çekme

# ─── Filtrelenen sezon ───
EXCLUDED_SEASON_ID = 2150

# ─── TEST_1 feature listesi (7 feature - baseline) ───
FEATURES_V1 = [
    "elo_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
]

# ─── TEST_2 feature listesi (genişletilmiş) ───
FEATURES_V2 = [
    # Temel güç farkları
    "elo_diff", "elo_diff_abs", "ppg_diff",
    # Takım performansı
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    # Form (farklı pencereler)
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    # Tutarlılık
    "home_consistency", "away_consistency",
    # Beraberlik eğilimi
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    # Gol istatistikleri
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    # Poisson
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    # H2H
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    # Phase 2: Venue-specific
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    # Phase 2: Fixture congestion
    "home_days_rest", "away_days_rest", "rest_diff",
]

# ─── Goals modelleri için feature listesi ───
FEATURES_GOALS = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    # Phase 2: Venue-specific
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    # Phase 2: Fixture congestion
    "home_days_rest", "away_days_rest", "rest_diff",
]
