"""
Soccer Match Prediction API

Serves predictions from 4 XGBoost models trained on Turkish Süper Lig data.

Feature computation mirrors training_2.py logic exactly:
- elo_diff         : home_current_elo - away_current_elo
- home_ppg         : home season points / home games played
- away_ppg         : away season points / away games played
- home_gd_per_game : home (goals_scored - goals_conceded) / games played
- away_gd_per_game : away (goals_scored - goals_conceded) / games played
- home_form_last5  : sum of points from team's last 5 matches (any venue)
- away_form_last5  : sum of points from team's last 5 matches (any venue)

Data sources (all loaded once at startup, held in memory):
- data/current_elo.parquet                                        → elo per team
- data/sportmonks/seasonal_processed/season_2025_2026_matches.parquet → rolling stats
- data/teams_all.json                                             → team metadata
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import ELO_PATH, MODELS_DIR, SEASON_PATH, SEASONS_DIR, TEAMS_PATH
from app.routes import analyze, health, predict, teams
from app.state import state
from app.utils.features import build_h2h_history, build_rolling_stats
from app.utils.loaders import load_all_seasons, load_elo_data, load_models, load_season_data, load_teams_registry

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Lifespan: Load everything once at startup ─────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts. Loads all 4 models and all data files
    into the `state` dict. On shutdown, clears it.
    """
    # Load models
    models = load_models(MODELS_DIR)
    state.update(models)

    # Load data
    elo_df = load_elo_data(ELO_PATH)
    season_df = load_season_data(SEASON_PATH)

    # Build H2H history from all past seasons + current season
    past_seasons = load_all_seasons(SEASONS_DIR)
    h2h_history = build_h2h_history(past_seasons + [season_df])

    state["elo_df"] = elo_df
    state["rolling_stats"] = build_rolling_stats(season_df)
    state["h2h_history"] = h2h_history
    state["team_registry"] = load_teams_registry(TEAMS_PATH, elo_df)

    logger.info(
        "Application startup complete. %d teams active, %d rolling stats entries, %d H2H pairs.",
        len(state.get("team_registry", [])),
        len(state.get("rolling_stats", [])),
        len(state.get("h2h_history", {})),
    )

    yield  # ── application runs here ──

    state.clear()
    logger.info("Application shutdown complete.")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Soccer Prediction API",
    description="XGBoost-based match outcome predictions for Süper Lig.",
    version="1.0.0",
    lifespan=lifespan,
)

# Include routers
app.include_router(health.router)
app.include_router(teams.router)
app.include_router(predict.router)
app.include_router(analyze.router)
