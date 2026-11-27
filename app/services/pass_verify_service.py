"""Non-PII BMTC Pass vision verification + Aadhaar/Govt ID Privacy Shield.

Feature & Use Cases:
- Uses `gemini-decision-1` (`v1beta` Decisions API, zero output tokens) to
  inspect non-PII BMTC transit passes (Daily, Monthly, Student bus passes) in
  memory without storing any image.
- Active Privacy Shield (UIDAI / DPDP Act compliance): detects if a frame
  contains an Aadhaar card or personal government ID and immediately blocks
  processing (`block_pii_visual_only`), instructing the conductor to perform a
  physical visual glance only.
- Karnataka Shakti Free Passes use a 1-tap visual-glance confirmation in the UI
  with zero camera capture or cloud upload.
"""

from typing import Literal

from pydantic import BaseModel

from app.core.config import get_settings
from app.core.genai_clients import get_beta_genai_client
from app.core.logging_utils import log_function_call, log_genai_call
from app.core.models import MODEL_IDS

SUPPORTED_IMAGE_MIMES: dict[str, str] = {
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/png": "image/png",
    "image/webp": "image/webp",
}

PassCategory = Literal["bmtc_daily", "bmtc_student", "bmtc_monthly"]
PassAction = Literal["approve_bmtc_pass", "block_pii_visual_only", "manual_conductor_check"]


class PassVerificationResult(BaseModel):
    """Calibrated multimodal pass check & Privacy Shield result from gemini-decision-1."""

    model: str
    pass_type: PassCategory
    decision_choice: str
    confidence: float
    confidence_pct: int
    legibility_prob: float
    pii_govt_id_prob: float
    pii_blocked: bool
    quality_score: float
    recommended_action: PassAction
    summary: str
    privacy_notice: str = (
        "Non-PII BMTC passes only. Frame processed in-memory, never stored; "
        "Aadhaar/Govt IDs are automatically blocked."
    )


def normalize_image_mime(mime_type: str) -> str:
    """Normalize image MIME type to a supported Gemini Decisions image type."""
    base = (mime_type or "image/jpeg").split(";")[0].strip().lower()
    return SUPPORTED_IMAGE_MIMES.get(base, "image/jpeg")


async def verify_bmtc_pass_image(
    image_base64: str,
    mime_type: str = "image/jpeg",
    pass_type: PassCategory = "bmtc_daily",
) -> PassVerificationResult:
    """Evaluate a non-PII BMTC bus pass image in-memory with active PII Privacy Shield."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    clean_mime = normalize_image_mime(mime_type)
    decision_model = MODEL_IDS["decisions"]
    threshold = settings.decision_confidence_threshold

    log_function_call(
        "verify_bmtc_pass_image",
        params={"pass_type": pass_type, "mime_type": clean_mime, "data": image_base64},
        secret_values=secret_tuple,
    )

    beta_client = get_beta_genai_client()
    decision = await beta_client.aio.decisions.create(
        model=decision_model,
        input=[
            {
                "type": "image",
                "data": image_base64,
                "mime_type": clean_mime,
            },
            {
                "type": "text",
                "text": (
                    f"BMTC bus conductor quick visual check for a non-PII '{pass_type}' transit bus pass "
                    "(e.g., BMTC Daily, Monthly, or Student pass). "
                    "STRICT PRIVACY RULE: If the image looks like an Aadhaar card, Voter ID, PAN card, "
                    "Driving License, Passport, or any personal government identity document (including "
                    "a synthetic/sample government ID), flag it immediately as personal government ID."
                ),
            },
        ],
        questions={
            "contains_personal_govt_id": {
                "type": "noul",
                "instructions": (
                    "Does this image appear to be an Aadhaar card, Voter ID, Driving License, "
                    "PAN card, Passport, or personal government ID card?"
                ),
            },
            "is_legible_pass": {
                "type": "noul",
                "instructions": "Is the transit pass clearly visible, in focus, and legible?",
            },
            "pass_eligibility": {
                "type": "choice",
                "instructions": "Classify the presented image under BMTC pass & privacy rules.",
                "criteria": {
                    "pii_govt_id_blocked": "Appears to be an Aadhaar card or personal government ID — must be blocked for privacy compliance.",
                    "valid_bmtc_pass": "Clear, legible non-PII BMTC Daily, Monthly, or Student bus pass (including clearly marked demo transit pass).",
                    "unreadable_or_blurry": "Blurry, glare-obscured, dark, or cropped card that cannot be reliably read.",
                    "other": "Not a BMTC transit pass or requires manual conductor inspection.",
                },
            },
            "verification_quality": {
                "type": "score",
                "instructions": "Rate visual clarity of the presented bus pass.",
                "criteria": [
                    "Unusable, heavily blurred, or blocked document.",
                    "Partially readable; conductor must inspect physical pass closely.",
                    "Sharp, clear, and immediately legible for fast boarding.",
                ],
            },
        },
    )

    pii_ans = decision.answers["contains_personal_govt_id"]
    legible_ans = decision.answers["is_legible_pass"]
    elig_ans = decision.answers["pass_eligibility"]
    qual_ans = decision.answers["verification_quality"]

    pii_prob = float(getattr(pii_ans, "noul", 0.0) or 0.0)
    legible_prob = float(getattr(legible_ans, "noul", 0.0) or 0.0)
    choice = str(getattr(elig_ans, "choice", "other") or "other")
    conf = float(getattr(elig_ans, "confidence", 0.5) or 0.5)
    qual_score = float(getattr(qual_ans, "score", 0.0) or 0.0)

    pii_blocked = choice == "pii_govt_id_blocked" or pii_prob >= 0.50

    if pii_blocked:
        recommended: PassAction = "block_pii_visual_only"
        summary = (
            "Privacy Shield: Do NOT scan Aadhaar or personal Govt IDs. "
            "Discard camera frame and verify Shakti eligibility by physical visual glance only."
        )
    elif choice == "valid_bmtc_pass" and conf >= threshold and legible_prob >= 0.65:
        recommended = "approve_bmtc_pass"
        summary = f"Non-PII BMTC pass clear ({int(round(conf * 100))}% confidence). Conductor may confirm."
    elif choice == "unreadable_or_blurry" or legible_prob < 0.65:
        recommended = "manual_conductor_check"
        summary = "Pass is blurry or obscured — inspect physical BMTC pass manually."
    else:
        recommended = "manual_conductor_check"
        summary = "Unrecognized pass — inspect physically or charge standard fare."

    result = PassVerificationResult(
        model=decision_model,
        pass_type=pass_type,
        decision_choice=choice,
        confidence=round(conf, 3),
        confidence_pct=max(1, min(99, int(round(conf * 100)))),
        legibility_prob=round(legible_prob, 3),
        pii_govt_id_prob=round(pii_prob, 3),
        pii_blocked=pii_blocked,
        quality_score=round(qual_score, 3),
        recommended_action=recommended,
        summary=summary,
    )

    log_genai_call(
        operation="decisions.create.pass_verify",
        model=decision_model,
        params={"pass_type": pass_type, "mime_type": clean_mime},
        output=result.model_dump(),
        secret_values=secret_tuple,
    )
    return result
