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

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.session import init_db
from app.dependencies.auth import verify_api_key
from app.middleware.rate_limit import RateLimitMiddleware
from app.routes import analyze, health, predict, teams
from app.routes import matches, tasks as tasks_route
from app.startup import load_app_state
from app.state import state
from app.tasks.broker import broker

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Database
    await init_db()
    logger.info("Database tables ready.")

    # Models + data (shared with worker via app/startup.py)
    load_app_state()

    # TaskIQ broker — API process only sends tasks, does not consume them
    await broker.startup()
    logger.info("Application startup complete.")

    yield

    await broker.shutdown()
    state.clear()
    logger.info("Application shutdown complete.")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Soccer Prediction API",
    description="XGBoost-based match outcome predictions for Süper Lig + multi-league.",
    version="2.0.0",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────────────────────

_allowed_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.add_middleware(
    RateLimitMiddleware,
    max_requests=int(os.getenv("RATE_LIMIT_MAX", "60")),
    window_seconds=int(os.getenv("RATE_LIMIT_WINDOW", "60")),
)

# ── Routers ───────────────────────────────────────────────────────────────────
_protected = [Depends(verify_api_key)]

app.include_router(health.router)  # public — liveness probe
app.include_router(teams.router, dependencies=_protected)
app.include_router(predict.router, dependencies=_protected)
app.include_router(analyze.router, dependencies=_protected)
app.include_router(matches.router, dependencies=_protected)
app.include_router(tasks_route.router, dependencies=_protected)
