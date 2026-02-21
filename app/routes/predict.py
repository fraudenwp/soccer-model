"""Match prediction endpoint."""

import json
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictRequest, PredictResponse
from app.state import state
from app.utils.features import assemble_features

router = APIRouter(tags=["Prediction"])

FEATURES = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg",
    "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_draw_rate", "away_draw_rate", "combined_draw_rate",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0",
    "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    # H2H
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
]

# Goals modeli draw-related feature'lar olmadan egitildi
GOALS_FEATURES = [
    f for f in FEATURES
    if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                 "pois_draw_prob", "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
]

# Over/Under modeli draw_rate'siz ama pois_draw_prob'lu egitildi
OVER_FEATURES = [
    f for f in FEATURES
    if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                 "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
]

# Draw bias (model config'den yukle)
_config_path = Path(__file__).parent.parent.parent / "models2" / "result_model_config.json"
DRAW_BIAS = 0.0
if _config_path.exists():
    with open(_config_path) as f:
        DRAW_BIAS = json.load(f).get("draw_bias", 0.0)


@router.post("/predict", response_model=PredictResponse)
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

    # Build feature vector
    X = assemble_features(
        home_team_id=request.home_team_id,
        away_team_id=request.away_team_id,
        elo_df=state["elo_df"],
        rolling_stats=state["rolling_stats"],
        h2h_history=state["h2h_history"],
        features=FEATURES,
    )

    # -- Model inference --
    result_proba = state["result_model"].predict_proba(X)[0].copy()

    # Apply draw bias for calibrated predictions
    if DRAW_BIAS > 0:
        result_proba[1] += DRAW_BIAS
        result_proba = result_proba / result_proba.sum()

    p_away_win = float(result_proba[0])
    p_draw     = float(result_proba[1])
    p_home_win = float(result_proba[2])

    X_goals = X[GOALS_FEATURES]
    home_goals_pred = float(state["home_goals_model"].predict(X_goals)[0])
    away_goals_pred = float(state["away_goals_model"].predict(X_goals)[0])

    p_over_2_5 = float(state["over25_model"].predict_proba(X[OVER_FEATURES])[0][1])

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
