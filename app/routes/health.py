"""Health check endpoint."""

from fastapi import APIRouter

from app.models.schemas import HealthResponse
from app.state import state

router = APIRouter(tags=["Monitoring"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Liveness probe. Returns 200 if the service is up and models are loaded.
    Docker healthcheck polls this endpoint.
    """
    return HealthResponse(
        status="ok",
        models_loaded=bool(state.get("result_model")),
        active_teams=len(state.get("team_registry", [])),
    )
