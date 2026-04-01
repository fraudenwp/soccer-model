"""Match prediction route."""

import asyncio
import logging
import time

from fastapi import APIRouter, HTTPException

from app.models.schemas import PredictRequest, PredictResponse
from app.services.prediction import predict_match

router = APIRouter(tags=["Prediction"])
logger = logging.getLogger(__name__)


@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if request.home_team_id == request.away_team_id:
        raise HTTPException(
            status_code=400,
            detail="home_team_id and away_team_id must be different.",
        )
    t0 = time.monotonic()
    try:
        # asyncio.to_thread runs the CPU-bound service in a thread pool,
        # so the event loop stays free to handle other requests concurrently.
        result = await asyncio.to_thread(predict_match, request.home_team_id, request.away_team_id)
        logger.info(
            "predict ok home=%d away=%d elapsed=%.3fs",
            request.home_team_id, request.away_team_id, time.monotonic() - t0,
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "predict failed home=%d away=%d elapsed=%.3fs",
            request.home_team_id, request.away_team_id, time.monotonic() - t0,
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
