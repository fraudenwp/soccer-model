"""fal.ai LLM service via OpenRouter Chat Completions API."""

import os
from typing import Any

import httpx
from fastapi import HTTPException

FAL_API_URL = "https://fal.run/openrouter/router/openai/v1/chat/completions"
_DEFAULT_TIMEOUT = 60.0


def _get_api_key() -> str:
    key = os.getenv("FAL_KEY")
    if not key:
        raise HTTPException(status_code=503, detail="FAL_KEY environment variable is not set.")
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
    Send a chat completion request to fal.ai OpenRouter API.

    Args:
        model:         Model identifier, e.g. "google/gemini-2.5-flash"
        prompt:        User message text
        system_prompt: Optional system instruction
        max_tokens:    Max tokens in response
        temperature:   Sampling temperature 0-2
        **kwargs:      Any additional fields passed directly to the API

    Returns:
        Raw API response dict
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
        "Authorization": f"Key {_get_api_key()}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        response = await client.post(FAL_API_URL, json=payload, headers=headers)

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail=f"fal.ai API error: {response.text}",
        )

    return response.json()
