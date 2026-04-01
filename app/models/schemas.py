"""Pydantic schemas for API requests and responses."""

from datetime import datetime
from enum import IntEnum, StrEnum


class ModelChoice(StrEnum):
    """Available LLM models for betting analysis."""
    # Free tier — OpenRouter
    qwen3_free      = "qwen/qwen3.6-plus-preview:free"
    # Fast & cheap — via OpenRouter
    gemini_flash    = "google/gemini-2.5-flash"
    # Smart
    gemini_pro      = "google/gemini-2.5-pro"
    claude_sonnet   = "anthropic/claude-sonnet-4.6"
    claude_opus     = "anthropic/claude-opus-4.6"
    gpt_4o          = "openai/gpt-4o"
    o3              = "openai/o3"

from pydantic import BaseModel, Field


class Team(IntEnum):
    """Current Süper Lig teams — value is the Sportmonks team ID."""
    galatasaray         = 34
    antalyaspor         = 81
    fenerbahce          = 88
    genclerbirligi      = 286
    alanyaspor          = 347
    besiktas            = 554
    kayserispor         = 643
    trabzonspor         = 688
    rizespor            = 1041
    kasimpasa           = 1071
    konyaspor           = 2632
    samsunspor          = 2811
    eyupspor            = 3224
    istanbul_basaksehir = 3702
    goztepe             = 3897
    fatih_karagumruk    = 3990
    gaziantep_fk        = 4192
    kocaelispor         = 13860


# ── Prediction ────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    home_team_id: int = Field(..., example=34, description="Sportmonks team ID for the home team")
    away_team_id: int = Field(..., example=88, description="Sportmonks team ID for the away team")


class PredictResponse(BaseModel):
    home_team_id: int
    away_team_id: int
    p_home_win: float = Field(..., description="Probability of home win (0-1)")
    p_draw: float = Field(..., description="Probability of draw (0-1)")
    p_away_win: float = Field(..., description="Probability of away win (0-1)")
    home_goals: float = Field(..., description="Predicted home goals (Poisson regressor)")
    away_goals: float = Field(..., description="Predicted away goals (Poisson regressor)")
    p_over_2_5: float = Field(..., description="Probability of over 2.5 total goals (0-1)")
    features_used: dict = Field(..., description="Feature values used for this prediction")


# ── Betting Analysis ──────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    home_team_id: int = Field(..., example=34, description="Home team ID (use /teams to list all available teams)")
    away_team_id: int = Field(..., example=88, description="Away team ID (use /teams to list all available teams)")
    model: ModelChoice = Field(
        default=ModelChoice.qwen3_free,
        description="LLM model for betting analysis.",
    )


class BetRecommendation(BaseModel):
    market: str = Field(..., description="Bet market, e.g. '1X2', 'Over/Under 2.5', 'BTTS'")
    pick: str = Field(..., description="Recommended pick, e.g. 'Home Win', 'Over', 'Yes'")
    confidence: str = Field(..., description="Confidence level: Düşük / Orta / Yüksek")
    reasoning: str = Field(..., description="Short explanation for this bet")


class FinalPick(BaseModel):
    recommended: bool = Field(..., description="Bahis öneriliyorsa True, önerilmiyorsa False")
    market: str | None = Field(None, description="Seçilen market (recommended=False ise null)")
    pick: str | None = Field(None, description="Seçilen tahmin (recommended=False ise null)")
    reasoning: str = Field(..., description="Karar gerekçesi — bahis varsa neden bu, yoksa neden oynanmadı")


class AnalyzeResponse(BaseModel):
    home_team: str
    away_team: str
    prediction: PredictResponse
    bets: list[BetRecommendation]
    final_pick: FinalPick = Field(..., description="LLM'in nihai kararı. Her zaman döner, reasoning her durumda açıklar.")
    summary: str = Field(..., description="Overall match analysis summary from LLM")


# ── Teams & Health ────────────────────────────────────────────────────────────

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


# ── Match management ──────────────────────────────────────────────────────────

class MatchCreate(BaseModel):
    home_team_id: int
    away_team_id: int
    match_date: datetime | None = None
    league: str | None = None


class MatchResultUpdate(BaseModel):
    home_score: int = Field(..., ge=0)
    away_score: int = Field(..., ge=0)


class PredictionRecord(BaseModel):
    id: int
    p_home_win: float
    p_draw: float
    p_away_win: float
    home_goals: float
    away_goals: float
    p_over_2_5: float
    is_correct: bool | None
    created_at: datetime


class AnalysisRecord(BaseModel):
    id: int
    prediction_id: int
    llm_model: str
    bets: list[BetRecommendation]
    final_pick_market: str | None
    final_pick_pick: str | None
    final_pick_recommended: bool
    final_pick_reasoning: str
    summary: str
    created_at: datetime


class MatchListItem(BaseModel):
    id: int
    home_team_id: int
    away_team_id: int
    home_team_name: str
    away_team_name: str
    match_date: datetime | None
    league: str | None
    status: str
    home_score: int | None
    away_score: int | None
    actual_result: str | None
    prediction_count: int
    latest_prediction: PredictionRecord | None
    latest_analysis: AnalysisRecord | None
    created_at: datetime


class MatchDetail(BaseModel):
    id: int
    home_team_id: int
    away_team_id: int
    home_team_name: str
    away_team_name: str
    match_date: datetime | None
    league: str | None
    status: str
    home_score: int | None
    away_score: int | None
    actual_result: str | None
    predictions: list[PredictionRecord]
    analyses: list[AnalysisRecord]
    created_at: datetime


class DeleteMatchResponse(BaseModel):
    match_id: int
    deleted_predictions: int
    deleted_analyses: int


class BulkDeleteRequest(BaseModel):
    ids: list[int] = Field(..., min_length=1, description="List of match IDs to delete")


class BulkDeleteResponse(BaseModel):
    deleted_matches: int
    deleted_predictions: int
    deleted_analyses: int
