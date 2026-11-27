"""Non-PII BMTC Pass verification API endpoint with active Aadhaar Privacy Shield.

Feature & Use Cases:
- `POST /api/passes/verify`: Evaluates a non-PII BMTC bus pass image in-memory
  via `gemini-decision-1` (`v1beta`) and blocks personal government IDs
  (Aadhaar/Voter ID/DL) for UIDAI & DPDP Act compliance.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.genai_clients import GeminiConfigError
from app.services.pass_verify_service import (
    PassCategory,
    PassVerificationResult,
    verify_bmtc_pass_image,
)

router = APIRouter(prefix="/api/passes", tags=["Pass Verification"])


class PassVerifyRequest(BaseModel):
    """Base64 image payload for in-memory non-PII BMTC pass verification."""

    image_base64: str = Field(..., min_length=16, description="Base64 image data (no data: prefix).")
    mime_type: str = Field(default="image/jpeg")
    pass_type: PassCategory = "bmtc_daily"


@router.post("/verify", response_model=PassVerificationResult)
async def verify_pass_endpoint(payload: PassVerifyRequest) -> PassVerificationResult:
    """Verify a non-PII BMTC bus pass via gemini-decision-1 (blocks Aadhaar/Govt IDs)."""
    cleaned_b64 = payload.image_base64.split(",")[-1].strip()
    try:
        return await verify_bmtc_pass_image(
            image_base64=cleaned_b64,
            mime_type=payload.mime_type,
            pass_type=payload.pass_type,
        )
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Pass verification error: {type(exc).__name__}",
        ) from exc
