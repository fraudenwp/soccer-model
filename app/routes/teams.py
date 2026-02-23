"""Teams endpoint for listing available teams."""

from fastapi import APIRouter

from app.models.schemas import TeamsResponse
from app.state import state

router = APIRouter(tags=["Data"])


@router.get("/teams", response_model=TeamsResponse)
async def list_teams():
    """
    Returns all team IDs currently active in the ELO dataset.
    These are the valid values for home_team_id and away_team_id in /predict.
    As of the 2025/2026 season there are 18 Süper Lig teams.
    """
    registry = state.get("team_registry", [])
    return TeamsResponse(count=len(registry), teams=registry)
