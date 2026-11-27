"""Depot Handover & Shakti Reimbursement Audit API endpoint.

Feature & Use Cases:
- `POST /api/audit/handover`: Runs deterministic cash/UPI/Shakti claim
  reconciliation + `gemini-decision-1` anomaly gate + `gemini-4-neon` bilingual
  (English + Kannada) depot handover report.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.genai_clients import GeminiConfigError
from app.services.audit_service import DepotHandoverReport, generate_depot_handover_report

router = APIRouter(prefix="/api/audit", tags=["Depot Audit & Handover"])


class DepotHandoverRequest(BaseModel):
    """Optional depot identifier for end-of-shift handover reconciliation."""

    depot_name: str = Field(default="BMTC Depot-27 (HSR / ORR)", min_length=2, max_length=120)


@router.post("/handover", response_model=DepotHandoverReport)
async def create_depot_handover(payload: DepotHandoverRequest) -> DepotHandoverReport:
    """Generate the live end-of-shift Depot Handover & Shakti reimbursement report."""
    try:
        return await generate_depot_handover_report(depot_name=payload.depot_name.strip())
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Depot audit error: {type(exc).__name__}",
        ) from exc
