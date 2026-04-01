"""SQLModel table definitions for the soccer prediction platform."""

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel


class Match(SQLModel, table=True):
    __tablename__ = "matches"

    id: Optional[int] = Field(default=None, primary_key=True)
    home_team_id: int
    away_team_id: int
    home_team_name: str
    away_team_name: str
    match_date: Optional[datetime] = None
    league: Optional[str] = None
    # scheduled → finished once result is entered
    status: str = Field(default="scheduled")
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    actual_result: Optional[str] = None  # "home" | "draw" | "away"
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Prediction(SQLModel, table=True):
    __tablename__ = "predictions"

    id: Optional[int] = Field(default=None, primary_key=True)
    match_id: int = Field(foreign_key="matches.id", index=True)
    p_home_win: float
    p_draw: float
    p_away_win: float
    home_goals: float
    away_goals: float
    p_over_2_5: float
    # Stored as JSONB — efficient querying if needed later
    features_used: Optional[dict[str, Any]] = Field(
        default=None, sa_column=Column(JSONB)
    )
    # Filled once match result is entered: was the model's top pick correct?
    is_correct: Optional[bool] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Analysis(SQLModel, table=True):
    __tablename__ = "analyses"

    id: Optional[int] = Field(default=None, primary_key=True)
    match_id: int = Field(foreign_key="matches.id", index=True)
    prediction_id: int = Field(foreign_key="predictions.id")
    llm_model: str
    # Array of {market, pick, confidence, reasoning}
    bets: Optional[list[dict[str, Any]]] = Field(
        default=None, sa_column=Column(JSONB)
    )
    final_pick_market: Optional[str] = None
    final_pick_pick: Optional[str] = None
    final_pick_recommended: bool = True
    final_pick_reasoning: str = ""
    summary: str = ""
    created_at: datetime = Field(default_factory=datetime.utcnow)
