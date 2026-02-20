"""Match prediction endpoint."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictRequest, PredictResponse
from app.state import state
from app.utils.features import assemble_features

router = APIRouter(tags=["Prediction"])

FEATURES = [
    "elo_diff",
    "home_ppg",
    "away_ppg",
    "home_gd_per_game",
    "away_gd_per_game",
    "home_form_last5",
    "away_form_last5",
]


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

    # Build feature vector (raises 404/422 on unknown/unplayed teams)
    X = assemble_features(
        home_team_id=request.home_team_id,
        away_team_id=request.away_team_id,
        elo_df=state["elo_df"],
        rolling_stats=state["rolling_stats"],
        features=FEATURES,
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
