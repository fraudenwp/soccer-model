"""TaskIQ broker, scheduler, and worker startup.

Architecture:
  - ListQueueBroker(Redis)  → API sends tasks, worker consumes them
  - RedisAsyncResultBackend → stores task results so wait_result() works
  - TaskiqScheduler         → runs cron tasks (separate scheduler process)
  - @broker.on_event("startup") → worker loads models before processing tasks
"""

import logging
import os

from taskiq.schedule_sources import LabelScheduleSource
from taskiq.scheduler.scheduler import TaskiqScheduler
from taskiq_redis import ListQueueBroker, RedisAsyncResultBackend

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

broker = ListQueueBroker(REDIS_URL).with_result_backend(
    RedisAsyncResultBackend(REDIS_URL)
)

scheduler = TaskiqScheduler(
    broker=broker,
    sources=[LabelScheduleSource(broker)],
)


@broker.on_event("startup")
async def _load_state_for_worker() -> None:
    """Load models + data into state when the worker process starts.

    Uses state["elo_df"] as a sentinel: if already set (API process loaded it),
    skip. If None (worker process), load everything.
    """
    from app.state import state as _state
    if _state.get("elo_df") is not None:
        return  # API process — already loaded in lifespan

    logging.basicConfig(level=logging.INFO)
    logger.info("Worker: loading models and data...")
    from app.startup import load_app_state
    load_app_state()
    logger.info("Worker: ready.")
