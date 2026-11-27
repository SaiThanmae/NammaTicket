"""Minimal Gemini text-prompt test endpoint."""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from app.services.gemini_service import (
    GeminiConfigError,
    GeminiUpstreamError,
    generate_text_response,
)

router = APIRouter(prefix="/gemini", tags=["Gemini"])


class GeminiTestRequest(BaseModel):
    """Request payload containing a text prompt for Gemini."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Text prompt to send to Gemini.",
    )

    @field_validator("prompt")
    @classmethod
    def validate_non_blank_prompt(cls, value: str) -> str:
        """Reject whitespace-only prompts."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty or whitespace only.")
        return cleaned


class GeminiTestResponse(BaseModel):
    """Response returned by the Gemini test endpoint."""

    model: str
    reply: str


@router.post("/test", response_model=GeminiTestResponse)
async def test_gemini_prompt(payload: GeminiTestRequest) -> GeminiTestResponse:
    """Send a text prompt to Gemini using the backend-configured API key."""
    try:
        model, reply = await generate_text_response(payload.prompt)
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiUpstreamError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return GeminiTestResponse(model=model, reply=reply)
