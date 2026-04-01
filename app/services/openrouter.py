"""OpenRouter LLM service — OpenAI-compatible Chat Completions API."""

import asyncio
import logging
import os
from typing import Any

import httpx
from fastapi import HTTPException

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
_DEFAULT_TIMEOUT = 300.0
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


async def _post(client: httpx.AsyncClient, payload: dict, headers: dict) -> dict:
    """Single HTTP call with retry logic. Returns parsed JSON response."""
    last_status = 0
    last_text = ""
    for attempt in range(1, _MAX_RETRIES + 2):
        logger.info(
            "OpenRouter request attempt=%d model=%s",
            attempt, payload.get("model"),
        )
        response = await client.post(OPENROUTER_API_URL, json=payload, headers=headers)
        if response.status_code == 200:
            try:
                raw_text = response.text
                logger.info("OpenRouter raw response: %s", raw_text[:3000])
                return response.json()
            except Exception as exc:
                logger.error("OpenRouter response parse error: %s", exc, exc_info=True)
                raise
        last_status = response.status_code
        last_text = response.text
        if response.status_code not in _RETRY_ON_STATUS or attempt == _MAX_RETRIES + 1:
            break
        wait = 2 ** (attempt - 1)
        logger.warning("OpenRouter %d on attempt %d, retrying in %ds", last_status, attempt, wait)
        await asyncio.sleep(wait)

    raise HTTPException(
        status_code=last_status,
        detail=f"OpenRouter API error: {last_text}",
    )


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
    Two-turn reasoning completion:
      1st call  — model reasons through the problem (reasoning_details preserved)
      2nd call  — model confirms and returns final structured JSON

    Returns the 2nd call's raw API response dict.
    """
    messages: list[dict] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    base_payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "reasoning": {"enabled": True},
        **kwargs,
    }

    headers = {
        "Authorization": f"Bearer {_get_api_key()}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        # ── Turn 1: reasoning ─────────────────────────────────────────────────
        first_response = await _post(
            client,
            {**base_payload, "messages": messages},
            headers,
        )
        first_message = first_response["choices"][0]["message"]
        logger.info("OpenRouter turn-1 content: %s", str(first_message.get("content", ""))[:500])

        # ── Turn 2: refine & return final JSON ────────────────────────────────
        # Preserve reasoning_details so the model continues from where it left off
        messages_turn2 = messages + [
            {
                "role": "assistant",
                "content": first_message.get("content"),
                "reasoning_details": first_message.get("reasoning_details"),
            },
            {
                "role": "user",
                "content": (
                    "Analizini gözden geçir ve yalnızca geçerli JSON döndür. "
                    "Başka hiçbir şey ekleme."
                ),
            },
        ]
        second_response = await _post(
            client,
            {**base_payload, "messages": messages_turn2},
            headers,
        )
        logger.info(
            "OpenRouter turn-2 content: %s",
            str(second_response["choices"][0]["message"].get("content", ""))[:500],
        )
        return second_response
