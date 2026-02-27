"""
Soccer Match Prediction API

Serves predictions from 4 XGBoost models trained on Süper Lig + multi-league data.

Feature computation mirrors training logic exactly:
- elo_diff         : home_current_elo - away_current_elo
- home_ppg         : home season points / home games played
- away_ppg         : away season points / away games played
- home_gd_per_game : home (goals_scored - goals_conceded) / games played
- away_gd_per_game : away (goals_scored - goals_conceded) / games played
- home_form_last5  : sum of points from team's last 5 matches (any venue)
- away_form_last5  : sum of points from team's last 5 matches (any venue)

Data sources (all loaded once at startup, held in memory):
- data/current_elo.parquet                                        → elo per team (Süper Lig)
- data/mackolik_current_elo.parquet                               → elo per team (multi-league)
- data/sportmonks/seasonal_processed/season_2025_2026_matches.parquet → rolling stats (Süper Lig)
- data/mackolik_current_season.parquet                            → rolling stats (multi-league)
- data/mackolik_all_history.parquet                               → H2H history (multi-league)
- data/teams_all.json + data/mackolik_teams.json                  → team metadata
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI

from app.config import (
    ELO_PATH, MODELS_DIR, SEASON_PATH, SEASONS_DIR, TEAMS_PATH,
    MACKOLIK_ELO_PATH, MACKOLIK_SEASON_PATH, MACKOLIK_HISTORY_PATH, MACKOLIK_TEAMS_PATH,
    LEAGUE_OFFSETS_PATH,
)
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

    # ── Süper Lig (Sportmonks) ────────────────────────────────────────────────
    elo_df = load_elo_data(ELO_PATH)
    season_df = load_season_data(SEASON_PATH)
    past_seasons = load_all_seasons(SEASONS_DIR)
    rolling_stats = build_rolling_stats(season_df)
    h2h_history = build_h2h_history(past_seasons + [season_df])

    # ── Mackolik (multi-league) ───────────────────────────────────────────────
    if MACKOLIK_ELO_PATH.exists():
        mac_elo = pd.read_parquet(MACKOLIK_ELO_PATH)
        # Sportmonks takımları öncelikli — çakışan ID'ler korunur
        existing_ids = set(elo_df["team_id"].tolist())
        mac_elo_new = mac_elo[~mac_elo["team_id"].isin(existing_ids)]
        elo_df = pd.concat([elo_df, mac_elo_new], ignore_index=True)
        logger.info("Mackolik ELO merged: %d yeni takım eklendi.", len(mac_elo_new))

    if MACKOLIK_SEASON_PATH.exists():
        mac_season = pd.read_parquet(MACKOLIK_SEASON_PATH)
        mac_rolling = build_rolling_stats(mac_season)
        # Sportmonks takımları öncelikli
        for tid, stats in mac_rolling.items():
            if tid not in rolling_stats:
                rolling_stats[tid] = stats
        logger.info("Mackolik rolling stats merged: %d yeni takım.", len(mac_rolling))

    if MACKOLIK_HISTORY_PATH.exists():
        mac_history_df = pd.read_parquet(MACKOLIK_HISTORY_PATH)
        mac_h2h = build_h2h_history([mac_history_df])
        # Mevcut H2H ile birleştir — mackolik kayıtları eklenir, sportmonks öncelikli değil (farklı takımlar)
        for key, matches in mac_h2h.items():
            if key not in h2h_history:
                h2h_history[key] = matches
        logger.info("Mackolik H2H merged: %d yeni pair.", len(mac_h2h))

    # ── Team registry (iki kaynaktan) ─────────────────────────────────────────
    # Sadece sportmonks ELO'su ile başla — mackolik takımları teams_all.json'da yok
    sportmonks_elo_df = load_elo_data(ELO_PATH)
    team_registry = load_teams_registry(TEAMS_PATH, sportmonks_elo_df)

    if MACKOLIK_TEAMS_PATH.exists():
        with open(MACKOLIK_TEAMS_PATH, encoding="utf-8") as f:
            mac_teams = json.load(f)
        existing_reg_ids = {t["team_id"] for t in team_registry}
        mac_in_rolling = set(rolling_stats.keys())
        for t in mac_teams:
            if t["id"] not in existing_reg_ids and t["id"] in mac_in_rolling:
                team_registry.append({"team_id": t["id"], "name": t["name"]})

    # ── League ELO offsets (cross-league strength correction) ─────────────────
    team_league_offsets: dict[int, float] = {}
    if LEAGUE_OFFSETS_PATH.exists() and MACKOLIK_TEAMS_PATH.exists():
        with open(LEAGUE_OFFSETS_PATH, encoding="utf-8") as f:
            league_offsets: dict[str, float] = json.load(f)
        with open(MACKOLIK_TEAMS_PATH, encoding="utf-8") as f:
            mac_teams_full = json.load(f)
        for t in mac_teams_full:
            offset = league_offsets.get(t.get("league", ""), 0.0)
            team_league_offsets[t["id"]] = offset
        logger.info(
            "League ELO offsets loaded: %d teams, range %.0f–%.0f",
            len(team_league_offsets),
            min(team_league_offsets.values()),
            max(team_league_offsets.values()),
        )

    state["elo_df"] = elo_df
    state["rolling_stats"] = rolling_stats
    state["h2h_history"] = h2h_history
    state["team_registry"] = team_registry
    state["team_league_offsets"] = team_league_offsets

    logger.info(
        "Application startup complete. %d teams active, %d rolling stats entries, %d H2H pairs.",
        len(state.get("team_registry", [])),
        len(state.get("rolling_stats", {})),
        len(state.get("h2h_history", {})),
    )

    yield  # ── application runs here ──

    state.clear()
    logger.info("Application shutdown complete.")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Soccer Prediction API",
    description="XGBoost-based match outcome predictions for Süper Lig + multi-league.",
    version="2.0.0",
    lifespan=lifespan,
)

# Include routers
app.include_router(health.router)
app.include_router(teams.router)
app.include_router(predict.router)
app.include_router(analyze.router)
