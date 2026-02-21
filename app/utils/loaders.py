"""Model and data loaders for the soccer prediction API."""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)


def load_models(models_dir: Path) -> dict:
    """Load all 4 XGBoost models from disk."""
    logger.info("Loading models from %s...", models_dir)
    models = {
        "result_model": joblib.load(models_dir / "result_model_xgb.pkl"),
        "home_goals_model": joblib.load(models_dir / "home_goals_model_xgb.pkl"),
        "away_goals_model": joblib.load(models_dir / "away_goals_model_xgb.pkl"),
        "over25_model": joblib.load(models_dir / "over25_model_xgb.pkl"),
    }
    logger.info("All 4 models loaded successfully.")
    return models


def load_elo_data(elo_path: Path) -> pd.DataFrame:
    """Load current ELO ratings for all teams."""
    logger.info("Loading ELO data from %s...", elo_path)
    return pd.read_parquet(elo_path)


def load_season_data(season_path: Path) -> pd.DataFrame:
    """Load current season match data."""
    logger.info("Loading season data from %s...", season_path)
    return pd.read_parquet(season_path)


def load_all_seasons(seasons_dir: Path, exclude_current: str = "season_2025_2026") -> list[pd.DataFrame]:
    """Load all historical season parquet files for H2H computation."""
    season_files = sorted(seasons_dir.glob("season_*_matches.parquet"))
    dfs = []
    for f in season_files:
        if exclude_current and exclude_current in f.name:
            continue
        dfs.append(pd.read_parquet(f))
    logger.info("Loaded %d historical seasons for H2H from %s.", len(dfs), seasons_dir)
    return dfs


def load_teams_registry(teams_path: Path, elo_df: pd.DataFrame) -> list[dict]:
    """
    Build team registry from teams_all.json and active ELO data.

    Maps team_id to team_name for all active teams in the current season.
    """
    logger.info("Loading teams registry from %s...", teams_path)
    with open(teams_path, "r", encoding="utf-8") as f:
        teams_raw = json.load(f)

    name_map = {t["id"]: t["name"] for t in teams_raw}
    active_team_ids = sorted(elo_df["team_id"].tolist())

    registry = [
        {"team_id": tid, "name": name_map.get(tid, f"team_{tid}")}
        for tid in active_team_ids
    ]

    logger.info("Team registry loaded: %d active teams.", len(registry))
    return registry
