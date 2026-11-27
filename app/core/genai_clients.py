"""Centralized Google GenAI v1 and v1beta client factory for NammaTicket.

Feature & Use Cases:
- Creates authenticated `google.genai.Client` instances strictly from the
  backend `GEMINI_API_KEY` environment variable loaded via `app.core.config`.
- Provides `get_genai_client()` (stable `v1` API for Gemini 4 Interactions,
  standard generation, and Gemini 3.8 Live) and `get_beta_genai_client()`
  (`v1beta` API required by `gemini-decision-1` Decisions API and Managed
  Agents).
"""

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


def get_genai_client() -> genai.Client:
    """Create a stable v1 Google GenAI client for Interactions and model calls."""
    return genai.Client(api_key=_require_api_key())


def get_beta_genai_client() -> genai.Client:
    """Create a v1beta Google GenAI client for the Decisions API and Managed Agents."""
    return genai.Client(
        api_key=_require_api_key(),
        http_options={"api_version": "v1beta"},
    )
