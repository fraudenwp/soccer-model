"""Application configuration."""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent  # /app inside container

MODELS_DIR = BASE_DIR / "models3"
ELO_PATH = BASE_DIR / "data" / "current_elo.parquet"
SEASON_PATH = BASE_DIR / "data" / "sportmonks" / "seasonal_processed" / "season_2025_2026_matches.parquet"
TEAMS_PATH = BASE_DIR / "data" / "teams_all.json"
SEASONS_DIR = BASE_DIR / "data" / "sportmonks" / "seasonal_processed"

# Mackolik extended coverage
MACKOLIK_ELO_PATH     = BASE_DIR / "data" / "mackolik_current_elo.parquet"
MACKOLIK_SEASON_PATH  = BASE_DIR / "data" / "mackolik_current_season.parquet"
MACKOLIK_HISTORY_PATH = BASE_DIR / "data" / "mackolik_all_history.parquet"
MACKOLIK_TEAMS_PATH   = BASE_DIR / "data" / "mackolik_teams.json"
LEAGUE_OFFSETS_PATH   = BASE_DIR / "data" / "league_elo_offsets.json"
