"""Gemini text generation service using the google-genai SDK.

Feature & Use Cases:
- Provides async text generation for the minimal `/gemini/test` endpoint using
  the centralized `v1` client from `app.core.genai_clients`.
- Logs sanitized GenAI requests/responses at INFO level, retries transient
  `503` (model overwhelmed) responses with short backoff, and redacts secrets
  from any upstream error messages.
"""

import asyncio

from google.genai import errors

from app.core.config import get_settings
from app.core.genai_clients import GeminiConfigError, get_genai_client
from app.core.logging_utils import log_function_call, log_genai_call
from app.core.models import MAX_RETRY_ATTEMPTS_503


class GeminiUpstreamError(Exception):
    """Raised when a Gemini API call fails."""


async def generate_text_response(prompt: str) -> tuple[str, str]:
    """Send a text prompt to Gemini and return (model_name, reply_text)."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    log_function_call(
        "generate_text_response",
        params={"model": settings.gemini_model, "prompt": prompt},
        secret_values=secret_tuple,
    )

    client = get_genai_client()
    response = None

    for attempt in range(MAX_RETRY_ATTEMPTS_503 + 1):
        try:
            response = await client.aio.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
            )
            break
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code == 503 and attempt < MAX_RETRY_ATTEMPTS_503:
                await asyncio.sleep(0.5 * (attempt + 1))
                continue

            raw_message = (getattr(exc, "message", None) or "").strip()
            safe_message = (
                raw_message.replace(settings.gemini_api_key, "[REDACTED]")
                if raw_message and settings.gemini_api_key
                else raw_message
            )
            if code in (400, 401, 403):
                detail = (
                    f"Gemini API rejected the request (status {code}): {safe_message}"
                    if safe_message
                    else f"Gemini API rejected the request (status {code}). Check your GEMINI_API_KEY and model access."
                )
                raise GeminiUpstreamError(detail) from exc
            if code == 404:
                raise GeminiUpstreamError(
                    f"Gemini model '{settings.gemini_model}' was not found (status 404). Set GEMINI_MODEL in .env to a supported model such as gemini-3.5-flash-lite."
                ) from exc
            if code is not None:
                detail = (
                    f"Gemini API request failed (status {code}): {safe_message}"
                    if safe_message
                    else f"Gemini API request failed (status {code})."
                )
                raise GeminiUpstreamError(detail) from exc
            raise GeminiUpstreamError("Gemini API request failed.") from exc
        except Exception as exc:
            raise GeminiUpstreamError("Unable to reach the Gemini API from the backend.") from exc

    reply_text = (response.text or "").strip() if response is not None else ""
    if not reply_text:
        raise GeminiUpstreamError("Gemini returned an empty response.")

    log_genai_call(
        operation="models.generate_content",
        model=settings.gemini_model,
        params={"contents": prompt},
        output={"reply": reply_text},
        secret_values=secret_tuple,
    )
    return settings.gemini_model, reply_text


__all__ = ["GeminiConfigError", "GeminiUpstreamError", "generate_text_response"]
