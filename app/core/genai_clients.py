"""Centralized Google GenAI v1 and v1beta client factory for NammaTicket.

Feature & Use Cases:
- Creates authenticated `google.genai.Client` instances strictly from the
  backend `GEMINI_API_KEY` environment variable loaded via `app.core.config`.
- Provides `get_genai_client()` (stable `v1` API for Gemini 4 Interactions,
  standard generation, and Gemini 3.8 Live) and `get_beta_genai_client()`
  (`v1beta` API required by `gemini-decision-1` Decisions API and Managed
  Agents).
"""

from functools import lru_cache

from google import genai

from app.core.config import get_settings

PLACEHOLDER_API_KEY = "your_gemini_api_key_here"


class GeminiConfigError(Exception):
    """Raised when GEMINI_API_KEY is missing or still set to the template placeholder."""


def _require_api_key() -> str:
    """Validate and return the backend GEMINI_API_KEY without ever logging it."""
    api_key = get_settings().gemini_api_key
    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise GeminiConfigError("GEMINI_API_KEY is not configured on the server.")
    return api_key


@lru_cache(maxsize=2)
def _cached_v1_client(api_key: str) -> genai.Client:
    """Reuse keep-alive HTTP/TLS connection pool for stable v1 Gemini calls."""
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=2)
def _cached_v1beta_client(api_key: str) -> genai.Client:
    """Reuse keep-alive HTTP/TLS connection pool for v1beta Decisions & TTS calls."""
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def get_genai_client() -> genai.Client:
    """Return a cached stable v1 Google GenAI client for Interactions and model calls."""
    return _cached_v1_client(_require_api_key())


def get_beta_genai_client() -> genai.Client:
    """Return a cached v1beta Google GenAI client for the Decisions API and TTS."""
    return _cached_v1beta_client(_require_api_key())
