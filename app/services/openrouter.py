"""OpenRouter LLM service — OpenAI-compatible Chat Completions API."""

import asyncio
import logging
import os
from typing import Any

import httpx
from fastapi import HTTPException

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
_DEFAULT_TIMEOUT = 120.0
_MAX_RETRIES = 2
_RETRY_ON_STATUS = {429, 502, 503, 504}

logger = logging.getLogger(__name__)


def _get_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503,
            detail="OPENROUTER_API_KEY environment variable is not set.",
        )
    return key


async def complete(
    *,
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 1.0,
    **kwargs: Any,
) -> dict:
    """
    Send a chat completion request to the OpenRouter API.

    Args:
        model:         Model identifier, e.g. "qwen/qwen3-plus:free"
        prompt:        User message text
        system_prompt: Optional system instruction
        max_tokens:    Max tokens in response
        temperature:   Sampling temperature 0-2
        **kwargs:      Any additional fields passed directly to the API

    Returns:
        Raw API response dict (OpenAI-compatible)
    """
    messages: list[dict[str, str]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **kwargs,
    }

    headers = {
        "Authorization": f"Bearer {_get_api_key()}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        last_status = 0
        last_text = ""
        for attempt in range(1, _MAX_RETRIES + 2):  # 1, 2, 3
            logger.info(
                "OpenRouter request attempt=%d model=%s messages=%s",
                attempt, payload.get("model"), str(payload.get("messages"))[:500],
            )
            response = await client.post(OPENROUTER_API_URL, json=payload, headers=headers)
            if response.status_code == 200:
                logger.info("OpenRouter raw response text: %s", response.text[:2000])
                data = response.json()
                logger.info("OpenRouter parsed response: %s", str(data)[:2000])
                return data
            last_status = response.status_code
            last_text = response.text
            if response.status_code not in _RETRY_ON_STATUS or attempt == _MAX_RETRIES + 1:
                break
            wait = 2 ** (attempt - 1)  # 1s, 2s
            logger.warning(
                "OpenRouter %d on attempt %d, retrying in %ds",
                last_status, attempt, wait,
            )
            await asyncio.sleep(wait)

    raise HTTPException(
        status_code=last_status,
        detail=f"OpenRouter API error: {last_text}",
    )
