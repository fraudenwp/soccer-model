"""Async database engine and session dependency."""

import os
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://soccer:soccer@localhost:5432/soccer",
)

engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True)

_AsyncSession: sessionmaker = sessionmaker(  # type: ignore[type-arg]
    engine, class_=AsyncSession, expire_on_commit=False
)


async def init_db() -> None:
    """Create all tables if they don't exist. Called once at startup."""
    # Import models so SQLModel.metadata knows about them before create_all
    from app.db import models as _  # noqa: F401
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency — yields an async DB session per request."""
    async with _AsyncSession() as session:
        yield session
