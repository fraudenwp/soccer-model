"""
Soccer Match Prediction API
============================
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
- data/form/recent_form.parquet                                   → last-5 form cache
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent  # /app inside container

MODELS_DIR     = BASE_DIR / "models2"
ELO_PATH       = BASE_DIR / "data" / "current_elo.parquet"
FORM_PATH      = BASE_DIR / "data" / "form" / "recent_form.parquet"
SEASON_PATH    = BASE_DIR / "data" / "sportmonks" / "seasonal_processed" / "season_2025_2026_matches.parquet"
TEAMS_PATH     = BASE_DIR / "data" / "teams_all.json"

# Feature column order must match training exactly.
FEATURES = [
    "elo_diff",
    "home_ppg",
    "away_ppg",
    "home_gd_per_game",
    "away_gd_per_game",
    "home_form_last5",
    "away_form_last5",
]

# ── Application State ─────────────────────────────────────────────────────────
# Stored in a plain dict so it is accessible inside the lifespan context and
# route handlers without relying on global module-level state that is hard to test.
state: dict[str, Any] = {}


# ── Feature Engineering ───────────────────────────────────────────────────────

def _points_from_goals(goals_for: int, goals_against: int) -> int:
    """Calculate points from match result (3 for win, 1 for draw, 0 for loss)."""
    if goals_for > goals_against:
        return 3
    elif goals_for == goals_against:
        return 1
    return 0


def _build_rolling_stats(df_season: pd.DataFrame) -> dict[int, dict]:
    """
    Replicates the rolling simulation from training_2.py.

    Iterates season matches in date order and accumulates per-team:
      - total points
      - total goals scored / conceded
      - games played
      - last 5 match points deque (for form)

    Returns a dict keyed by team_id with the CURRENT (post-all-played-matches)
    snapshot, which is exactly the pre-match state for the NEXT fixture.

    NOTE: This runs once at startup and is O(n_matches). With 180 matches it
    is effectively instantaneous (<10ms).
    """
    df = df_season.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H-%M-%S")
    df = df.sort_values("date").reset_index(drop=True)

    team_stats: dict[int, dict] = {}

    for _, row in df.iterrows():
        home = int(row["home_id"])
        away = int(row["away_id"])

        # Skip unplayed fixtures (scores would be 0/NaN for future matches).
        # The season file only contains finished matches so this is a safety guard.
        if pd.isna(row["home_goals"]) or pd.isna(row["away_goals"]):
            continue

        for team_id in (home, away):
            if team_id not in team_stats:
                team_stats[team_id] = {
                    "points": 0,
                    "goals_scored": 0,
                    "goals_conceded": 0,
                    "played": 0,
                    "last_5_points": [],   # sliding window, max length 5
                }

        hg = int(row["home_goals"])
        ag = int(row["away_goals"])

        h_pts = _points_from_goals(hg, ag)
        a_pts = _points_from_goals(ag, hg)

        # Update home
        s = team_stats[home]
        s["points"]        += h_pts
        s["goals_scored"]  += hg
        s["goals_conceded"] += ag
        s["played"]        += 1
        s["last_5_points"].append(h_pts)
        if len(s["last_5_points"]) > 5:
            s["last_5_points"].pop(0)

        # Update away
        s = team_stats[away]
        s["points"]        += a_pts
        s["goals_scored"]  += ag
        s["goals_conceded"] += hg
        s["played"]        += 1
        s["last_5_points"].append(a_pts)
        if len(s["last_5_points"]) > 5:
            s["last_5_points"].pop(0)

    return team_stats


def _assemble_features(
    home_team_id: int,
    away_team_id: int,
    elo_df: pd.DataFrame,
    rolling_stats: dict[int, dict],
) -> pd.DataFrame:
    """
    Assembles the 7-feature vector required by all four models.

    Raises HTTPException 404 if either team_id is not found in ELO data.
    Raises HTTPException 422 if either team has no rolling stats (no matches played).
    """

    # ── ELO lookup ────────────────────────────────────────────────────────────
    home_elo_row = elo_df[elo_df["team_id"] == home_team_id]
    away_elo_row = elo_df[elo_df["team_id"] == away_team_id]

    if home_elo_row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"home_team_id {home_team_id} not found in ELO data."
        )
    if away_elo_row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"away_team_id {away_team_id} not found in ELO data."
        )

    home_elo = float(home_elo_row["current_elo"].iloc[0])
    away_elo = float(away_elo_row["current_elo"].iloc[0])
    elo_diff = home_elo - away_elo

    # ── Rolling stats lookup ──────────────────────────────────────────────────
    def _get_stats(team_id: int, role: str) -> dict:
        if team_id not in rolling_stats:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{role}_team_id {team_id} has no played matches in the "
                    "current season. Cannot compute rolling features."
                ),
            )
        return rolling_stats[team_id]

    home_stats = _get_stats(home_team_id, "home")
    away_stats = _get_stats(away_team_id, "away")

    # ── Feature computation ───────────────────────────────────────────────────
    # Matches training_2.py lines 135-140 exactly.
    # replace(0, 1) on games played avoids div-by-zero for season's first match.
    h_played = max(home_stats["played"], 1)
    a_played = max(away_stats["played"], 1)

    home_ppg         = home_stats["points"] / h_played
    away_ppg         = away_stats["points"] / a_played
    home_gd_per_game = (home_stats["goals_scored"] - home_stats["goals_conceded"]) / h_played
    away_gd_per_game = (away_stats["goals_scored"] - away_stats["goals_conceded"]) / a_played
    home_form_last5  = float(sum(home_stats["last_5_points"]))
    away_form_last5  = float(sum(away_stats["last_5_points"]))

    feature_vector = {
        "elo_diff":         elo_diff,
        "home_ppg":         home_ppg,
        "away_ppg":         away_ppg,
        "home_gd_per_game": home_gd_per_game,
        "away_gd_per_game": away_gd_per_game,
        "home_form_last5":  home_form_last5,
        "away_form_last5":  away_form_last5,
    }

    return pd.DataFrame([feature_vector], columns=FEATURES)


# ── Lifespan: Load everything once at startup ─────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when the server starts. Loads all 4 models and all 3 data files
    into the module-level `state` dict. On shutdown, clears it.
    """
    logger.info("Loading models...")
    state["result_model"] = joblib.load(MODELS_DIR / "result_model_xgb.pkl")
    state["home_goals_model"] = joblib.load(MODELS_DIR / "home_goals_model_xgb.pkl")
    state["away_goals_model"] = joblib.load(MODELS_DIR / "away_goals_model_xgb.pkl")
    state["over25_model"]     = joblib.load(MODELS_DIR / "over25_model_xgb.pkl")
    logger.info("All 4 models loaded.")

    logger.info("Loading data files...")
    elo_df    = pd.read_parquet(ELO_PATH)
    season_df = pd.read_parquet(SEASON_PATH)

    # Store ELO DataFrame for lookups
    state["elo_df"] = elo_df

    # Build and cache rolling stats dict from season matches
    # This is O(180 rows) and runs in <10ms
    state["rolling_stats"] = _build_rolling_stats(season_df)

    # Build team registry: {team_id -> team_name} from teams_all.json
    # Teams in current_elo are the 18 active Süper Lig teams this season
    with open(TEAMS_PATH, "r", encoding="utf-8") as f:
        teams_raw = json.load(f)
    name_map = {t["id"]: t["name"] for t in teams_raw}
    active_team_ids = sorted(elo_df["team_id"].tolist())
    state["team_registry"] = [
        {"team_id": tid, "name": name_map.get(tid, f"team_{tid}")}
        for tid in active_team_ids
    ]

    logger.info(
        "Data loaded. %d teams active, %d rolling stats entries.",
        len(active_team_ids),
        len(state["rolling_stats"]),
    )

    yield  # ── application runs here ──

    state.clear()
    logger.info("Shutdown complete.")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Soccer Prediction API",
    description="XGBoost-based match outcome predictions for Süper Lig.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    home_team_id: int = Field(..., example=34,  description="Sportmonks team ID for the home team")
    away_team_id: int = Field(..., example=88, description="Sportmonks team ID for the away team")


class PredictResponse(BaseModel):
    home_team_id:  int
    away_team_id:  int
    p_home_win:    float = Field(..., description="Probability of home win (0-1)")
    p_draw:        float = Field(..., description="Probability of draw (0-1)")
    p_away_win:    float = Field(..., description="Probability of away win (0-1)")
    home_goals:    float = Field(..., description="Predicted home goals (Poisson regressor)")
    away_goals:    float = Field(..., description="Predicted away goals (Poisson regressor)")
    p_over_2_5:    float = Field(..., description="Probability of over 2.5 total goals (0-1)")
    features_used: dict  = Field(..., description="The 7 feature values used for this prediction")


class TeamInfo(BaseModel):
    team_id: int
    name: str


class TeamsResponse(BaseModel):
    count: int
    teams: list[TeamInfo]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    active_teams: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    """
    Liveness probe. Returns 200 if the service is up and models are loaded.
    Docker healthcheck polls this endpoint.
    """
    return HealthResponse(
        status="ok",
        models_loaded=bool(state.get("result_model")),
        active_teams=len(state.get("team_registry", [])),
    )


@app.get("/teams", response_model=TeamsResponse, tags=["Data"])
def list_teams():
    """
    Returns all team IDs currently active in the ELO dataset.
    These are the valid values for home_team_id and away_team_id in /predict.
    As of the 2025/2026 season there are 18 Süper Lig teams.
    """
    registry = state.get("team_registry", [])
    return TeamsResponse(count=len(registry), teams=registry)


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(request: PredictRequest):
    """
    Runs all 4 XGBoost models and returns a combined prediction.

    Match result classes:
      0 = Away Win
      1 = Draw
      2 = Home Win
    """
    if request.home_team_id == request.away_team_id:
        raise HTTPException(
            status_code=400,
            detail="home_team_id and away_team_id must be different."
        )

    # Build feature vector (raises 404/422 on unknown/unplayed teams)
    X = _assemble_features(
        home_team_id=request.home_team_id,
        away_team_id=request.away_team_id,
        elo_df=state["elo_df"],
        rolling_stats=state["rolling_stats"],
    )

    # ── Model inference ───────────────────────────────────────────────────────
    # result_model: XGBClassifier, predict_proba returns [p_away, p_draw, p_home]
    # Class mapping: 0=Away Win, 1=Draw, 2=Home Win
    result_proba = state["result_model"].predict_proba(X)[0]
    p_away_win = float(result_proba[0])
    p_draw     = float(result_proba[1])
    p_home_win = float(result_proba[2])

    # home_goals_model / away_goals_model: XGBRegressor with Poisson objective
    home_goals_pred = float(state["home_goals_model"].predict(X)[0])
    away_goals_pred = float(state["away_goals_model"].predict(X)[0])

    # over25_model: XGBClassifier, predict_proba[:,1] = P(over 2.5)
    p_over_2_5 = float(state["over25_model"].predict_proba(X)[0][1])

    return PredictResponse(
        home_team_id=request.home_team_id,
        away_team_id=request.away_team_id,
        p_home_win=round(p_home_win, 4),
        p_draw=round(p_draw, 4),
        p_away_win=round(p_away_win, 4),
        home_goals=round(home_goals_pred, 2),
        away_goals=round(away_goals_pred, 2),
        p_over_2_5=round(p_over_2_5, 4),
        features_used=X.iloc[0].to_dict(),
    )
