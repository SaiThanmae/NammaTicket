"""Application settings loaded from environment variables for NammaTicket.

Feature & Use Cases:
- Loads local `.env` values via `python-dotenv` without exposing secrets.
- Centralizes runtime app metadata, default Gemini model selection (sourced
  from `app.core.models.MODEL_IDS`), and Decisions API confidence thresholds.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.core.models import DEFAULT_DECISION_CONFIDENCE_THRESHOLD, MODEL_IDS

load_dotenv()


class Settings(BaseModel):
    """Configuration values for the NammaTicket backend."""

    app_name: str = Field(default_factory=lambda: os.getenv("APP_NAME", "NammaTicket API"))
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    app_version: str = "0.1.0"
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip(),
        repr=False,
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", MODEL_IDS["text_fast_lite"]).strip()
        or MODEL_IDS["text_fast_lite"]
    )
    decision_confidence_threshold: float = Field(
        default_factory=lambda: float(
            os.getenv(
                "DECISION_CONFIDENCE_THRESHOLD",
                str(DEFAULT_DECISION_CONFIDENCE_THRESHOLD),
            )
        )
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
