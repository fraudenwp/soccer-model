"""Pydantic schemas for API requests and responses."""

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Request schema for match prediction."""
    home_team_id: int = Field(..., example=34, description="Sportmonks team ID for the home team")
    away_team_id: int = Field(..., example=88, description="Sportmonks team ID for the away team")


class PredictResponse(BaseModel):
    """Response schema for match prediction."""
    home_team_id: int
    away_team_id: int
    p_home_win: float = Field(..., description="Probability of home win (0-1)")
    p_draw: float = Field(..., description="Probability of draw (0-1)")
    p_away_win: float = Field(..., description="Probability of away win (0-1)")
    home_goals: float = Field(..., description="Predicted home goals (Poisson regressor)")
    away_goals: float = Field(..., description="Predicted away goals (Poisson regressor)")
    p_over_2_5: float = Field(..., description="Probability of over 2.5 total goals (0-1)")
    features_used: dict = Field(..., description="The 7 feature values used for this prediction")


class TeamInfo(BaseModel):
    """Team information schema."""
    team_id: int
    name: str


class TeamsResponse(BaseModel):
    """Response schema for teams list."""
    count: int
    teams: list[TeamInfo]


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str
    models_loaded: bool
    active_teams: int
