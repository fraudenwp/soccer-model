"""Prediction service — core business logic for match outcome predictions."""

import json
from pathlib import Path

from app.models.schemas import PredictResponse
from app.state import state
from app.utils.features import assemble_features

# ── Feature lists ──────────────────────────────────────────────────────────────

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

# Load pruned features if available (Phase 3 feature selection)
_pruned_path = Path(__file__).parent.parent.parent / "models3" / "pruned_features.json"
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

# Superset of all features needed to build the full feature vector once
ALL_FEATURES = list(dict.fromkeys(_FULL_FEATURES + FEATURES + GOALS_FEATURES + OVER_FEATURES))

# ── Model config ───────────────────────────────────────────────────────────────

_config_path = Path(__file__).parent.parent.parent / "models3" / "result_model_config.json"
DRAW_BIAS = 0.0
STACKING_ENABLED = False
if _config_path.exists():
    with open(_config_path) as f:
        _cfg = json.load(f)
        DRAW_BIAS = _cfg.get("draw_bias", 0.0)
        STACKING_ENABLED = _cfg.get("stacking", False)


# ── Service function ───────────────────────────────────────────────────────────

def predict_match(home_team_id: int, away_team_id: int) -> PredictResponse:
    """
    Run the full prediction pipeline for a single match.

    Pipeline:
      1. Assemble feature vector from ELO + rolling stats + H2H
      2. Goals models (base layer)
      3. Result & Over/Under models (optionally stacked with goals meta-features)
      4. Apply draw bias calibration

    Match result class order: 0=Away Win, 1=Draw, 2=Home Win
    """
    # Step 1: Build full feature vector
    X = assemble_features(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        elo_df=state["elo_df"],
        rolling_stats=state["rolling_stats"],
        h2h_history=state["h2h_history"],
        features=ALL_FEATURES,
        team_league_offsets=state.get("team_league_offsets"),
    )

    # Step 2: Goals predictions (base layer)
    goals_cols = [f for f in GOALS_FEATURES if f in X.columns]
    X_goals = X[goals_cols]
    home_goals_pred = float(state["home_goals_model"].predict(X_goals)[0])
    away_goals_pred = float(state["away_goals_model"].predict(X_goals)[0])

    # Step 3: Build feature slices (with optional stacking meta-features)
    result_cols = [f for f in FEATURES if f in X.columns]
    over_cols = [f for f in OVER_FEATURES if f in X.columns]

    if STACKING_ENABLED:
        X_result = X[result_cols].copy()
        X_result["pred_home_goals"] = home_goals_pred
        X_result["pred_away_goals"] = away_goals_pred
        X_result["pred_total_goals"] = home_goals_pred + away_goals_pred

        X_over = X[over_cols].copy()
        X_over["pred_home_goals"] = home_goals_pred
        X_over["pred_away_goals"] = away_goals_pred
        X_over["pred_total_goals"] = home_goals_pred + away_goals_pred
    else:
        X_result = X[result_cols]
        X_over = X[over_cols]

    # Step 4: Result model
    result_proba = state["result_model"].predict_proba(X_result)[0].copy()
    if DRAW_BIAS > 0:
        result_proba[1] += DRAW_BIAS
        result_proba = result_proba / result_proba.sum()

    # Step 5: Over/Under model
    p_over_2_5 = float(state["over25_model"].predict_proba(X_over)[0][1])

    return PredictResponse(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        p_home_win=round(float(result_proba[2]), 4),
        p_draw=round(float(result_proba[1]), 4),
        p_away_win=round(float(result_proba[0]), 4),
        home_goals=round(home_goals_pred, 2),
        away_goals=round(away_goals_pred, 2),
        p_over_2_5=round(p_over_2_5, 4),
        features_used=X.iloc[0].to_dict(),
    )
