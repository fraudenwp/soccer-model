"""Task management routes — manual trigger for background tasks."""

import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.tasks.daily_matches import fetch_and_predict_daily

router = APIRouter(prefix="/tasks", tags=["Tasks"])
logger = logging.getLogger(__name__)


class TaskRunResponse(BaseModel):
    message: str
    date: str
    task_id: str


class TaskResultResponse(BaseModel):
    processed: int
    skipped: int
    errors: int
    date: str


def _validate_date(date: str | None) -> str:
    target = date or datetime.utcnow().strftime("%d/%m/%Y")
    try:
        datetime.strptime(target, "%d/%m/%Y")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format '{target}'. Use DD/MM/YYYY.",
        )
    return target


@router.post("/fetch-daily", response_model=TaskRunResponse)
async def trigger_fetch_daily(date: str | None = None) -> TaskRunResponse:
    """
    Send the daily fetch+predict task to the Redis queue.
    Returns immediately — the worker picks it up in the background.

    `date`: DD/MM/YYYY format, defaults to today (UTC).
    """
    target_date = _validate_date(date)
    task = await fetch_and_predict_daily.kiq(target_date)
    logger.info("fetch_and_predict_daily queued for %s (task_id=%s)", target_date, task.task_id)
    return TaskRunResponse(
        message="Task queued. Worker will process it shortly.",
        date=target_date,
        task_id=str(task.task_id),
    )


class WeeklyFetchResponse(BaseModel):
    queued_dates: list[str]
    task_ids: list[str]


@router.post("/fetch-week", response_model=WeeklyFetchResponse)
async def trigger_fetch_week(days: int = 7) -> WeeklyFetchResponse:
    """
    Son `days` günün maçlarını sırayla kuyruğa gönderir (default: 7).
    Her gün için ayrı task — worker paralel işler.
    """
    today = datetime.now(timezone.utc).date()
    queued_dates = []
    task_ids = []
    for i in range(days - 1, -1, -1):  # eskiden yeniye
        d = today - timedelta(days=i)
        date_str = d.strftime("%d/%m/%Y")
        task = await fetch_and_predict_daily.kiq(date_str)
        queued_dates.append(date_str)
        task_ids.append(str(task.task_id))
        logger.info("Queued %s (task_id=%s)", date_str, task.task_id)
    return WeeklyFetchResponse(queued_dates=queued_dates, task_ids=task_ids)


@router.post("/fetch-daily/sync", response_model=TaskResultResponse)
async def trigger_fetch_daily_sync(date: str | None = None) -> TaskResultResponse:
    """
    Send the task and wait for the result (up to 120 s).
    Useful for testing or when you need to confirm the outcome.
    """
    target_date = _validate_date(date)
    task = await fetch_and_predict_daily.kiq(target_date)

    result = await task.wait_result(timeout=120)
    if result.is_err:
        raise HTTPException(status_code=500, detail=f"Task failed: {result.error}")

    return TaskResultResponse(**result.return_value)
