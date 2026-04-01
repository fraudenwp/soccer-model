"""API key verification dependency."""

import os

from fastapi import HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(_API_KEY_HEADER)) -> None:
    """
    Validates the X-API-Key header against the API_KEY env var.
    If API_KEY is not set the check is skipped (dev mode).
    """
    expected = os.getenv("API_KEY")
    if not expected:
        return  # dev mode — no key configured, allow all
    if api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
