"""Match prediction endpoint — Ensemble/Stacking architecture."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictRequest, PredictResponse
from app.state import state
from app.utils.features import assemble_features

router = APIRouter(tags=["Prediction"])

# ─── Full feature lists (fallback) ───
_FULL_FEATURES = [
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
    "h2h_matches", "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "h2h_home_win_rate", "h2h_draw_rate",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    "home_days_rest", "away_days_rest", "rest_diff",
]

_FULL_GOALS_FEATURES = [
    "elo_diff", "elo_diff_abs", "ppg_diff",
    "home_ppg", "away_ppg", "home_gd_per_game", "away_gd_per_game",
    "home_form_last5", "away_form_last5",
    "home_form_last3", "away_form_last3",
    "home_form_last2", "away_form_last2",
    "home_consistency", "away_consistency",
    "home_goals_per_game", "away_goals_per_game",
    "home_conceded_per_game", "away_conceded_per_game",
    "home_avg_goals_last5", "away_avg_goals_last5",
    "home_avg_conceded_last5", "away_avg_conceded_last5",
    "pois_home_p0", "pois_away_p0", "pois_home_p1", "pois_away_p1",
    "pois_draw_prob", "expected_total_goals",
    "h2h_home_goals_avg", "h2h_away_goals_avg",
    "home_home_ppg", "home_home_gd_per_game",
    "home_home_goals_per_game", "home_home_conceded_per_game",
    "away_away_ppg", "away_away_gd_per_game",
    "away_away_goals_per_game", "away_away_conceded_per_game",
    "venue_ppg_diff",
    "home_days_rest", "away_days_rest", "rest_diff",
]

# ─── Load pruned features if available (Phase 3) ───
_pruned_path = Path(__file__).parent.parent.parent / "models2" / "pruned_features.json"
if _pruned_path.exists():
    with open(_pruned_path) as f:
        _pruned = json.load(f)
    FEATURES = _pruned["result_features"]
    GOALS_FEATURES = _pruned["goals_features"]
    OVER_FEATURES = _pruned["over_features"]
else:
    FEATURES = _FULL_FEATURES
    GOALS_FEATURES = _FULL_GOALS_FEATURES
    OVER_FEATURES = [
        f for f in _FULL_FEATURES
        if f not in ("home_draw_rate", "away_draw_rate", "combined_draw_rate",
                     "h2h_draws", "h2h_draw_rate", "h2h_home_win_rate")
    ]

# All features needed for building feature vector (superset)
ALL_FEATURES = list(set(_FULL_FEATURES + FEATURES + GOALS_FEATURES + OVER_FEATURES))

# Meta-features from stacking (goals → result/over25)
META_FEATURES = ["pred_home_goals", "pred_away_goals", "pred_total_goals"]

# Draw bias (model config'den yukle)
_config_path = Path(__file__).parent.parent.parent / "models2" / "result_model_config.json"
DRAW_BIAS = 0.0
_STACKING_ENABLED = False
if _config_path.exists():
    with open(_config_path) as f:
        _cfg = json.load(f)
        DRAW_BIAS = _cfg.get("draw_bias", 0.0)
        _STACKING_ENABLED = _cfg.get("stacking", False)


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Ensemble/Stacking prediction pipeline:
      1. Build base features
      2. Run goals models (base layer)
      3. Add goals predictions as meta-features
      4. Run result & over25 models (stacked layer)

    Match result classes:
      0 = Away Win, 1 = Draw, 2 = Home Win
    """
    if request.home_team_id == request.away_team_id:
        raise HTTPException(
            status_code=400,
            detail="home_team_id and away_team_id must be different."
        )

    # Step 1: Build base feature vector (full superset)
    X = assemble_features(
        home_team_id=request.home_team_id,
        away_team_id=request.away_team_id,
        elo_df=state["elo_df"],
        rolling_stats=state["rolling_stats"],
        h2h_history=state["h2h_history"],
        features=ALL_FEATURES,
    )

    # Step 2: Goals predictions (base layer)
    goals_cols = [f for f in GOALS_FEATURES if f in X.columns]
    X_goals = X[goals_cols]
    home_goals_pred = float(state["home_goals_model"].predict(X_goals)[0])
    away_goals_pred = float(state["away_goals_model"].predict(X_goals)[0])

    # Step 3: Build stacked feature vectors with meta-features
    if _STACKING_ENABLED:
        result_cols = [f for f in FEATURES if f in X.columns]
        X_result = X[result_cols].copy()
        X_result["pred_home_goals"] = home_goals_pred
        X_result["pred_away_goals"] = away_goals_pred
        X_result["pred_total_goals"] = home_goals_pred + away_goals_pred

        over_cols = [f for f in OVER_FEATURES if f in X.columns]
        X_over = X[over_cols].copy()
        X_over["pred_home_goals"] = home_goals_pred
        X_over["pred_away_goals"] = away_goals_pred
        X_over["pred_total_goals"] = home_goals_pred + away_goals_pred
    else:
        result_cols = [f for f in FEATURES if f in X.columns]
        X_result = X[result_cols]
        over_cols = [f for f in OVER_FEATURES if f in X.columns]
        X_over = X[over_cols]

    # Step 4: Result model (stacked)
    result_proba = state["result_model"].predict_proba(X_result)[0].copy()

    if DRAW_BIAS > 0:
        result_proba[1] += DRAW_BIAS
        result_proba = result_proba / result_proba.sum()

    p_away_win = float(result_proba[0])
    p_draw     = float(result_proba[1])
    p_home_win = float(result_proba[2])

    # Step 5: Over/Under model (stacked)
    p_over_2_5 = float(state["over25_model"].predict_proba(X_over)[0][1])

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
