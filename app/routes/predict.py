"""Match prediction route."""

import asyncio

from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictRequest, PredictResponse
from app.services.prediction import predict_match

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if request.home_team_id == request.away_team_id:
        raise HTTPException(
            status_code=400,
            detail="home_team_id and away_team_id must be different.",
        )
    # asyncio.to_thread runs the CPU-bound service in a thread pool,
    # so the event loop stays free to handle other requests concurrently.
    return await asyncio.to_thread(predict_match, request.home_team_id, request.away_team_id)
