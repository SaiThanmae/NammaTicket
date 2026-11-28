"""End-of-shift Depot Handover & Karnataka Shakti Reimbursement Audit service.

Feature & Use Cases:
- Deterministically reconciles conductor cash-to-deposit, UPI settled total,
  voided tickets, and the estimated Karnataka Government Shakti Scheme
  reimbursement claim (actual ₹ value of zero-fare rides by stage).
- Runs `gemini-decision-1` (`v1beta` Decisions API) to gate whether the shift
  is clear for fast depot sign-off or requires Depot Manager review (e.g., high
  void rate).
- Runs `gemini-4-neon` (`v1` Interactions API + Pydantic `response_format`) to
  produce a crisp bilingual English + Kannada (ಕನ್ನಡ) Depot Handover Brief.
"""

import asyncio
from datetime import datetime
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.genai_clients import get_beta_genai_client, get_genai_client
from app.core.logging_utils import log_function_call, log_genai_call
from app.core.models import MODEL_IDS
from app.services.fare_service import _stage_adult_fare, shift_ledger


class BilingualHandoverBrief(BaseModel):
    """Structured English + Kannada Depot Handover report from Gemini 4 Neon."""

    english_summary: str = Field(description="2-sentence operational shift summary for BMTC depot cashier.")
    kannada_summary: str = Field(description="Concise 1-2 sentence shift summary in natural Kannada script.")
    action_checklist: list[str] = Field(
        default_factory=list,
        description="2 to 3 short, actionable depot handover checklist items.",
    )


class AuditRiskGate(BaseModel):
    """Calibrated shift anomaly gate returned by gemini-decision-1."""

    model: str
    handover_status: Literal["clear_for_signoff", "depot_manager_review", "other"]
    confidence_pct: int
    anomaly_prob: float
    risk_score: float
    requires_manager_review: bool


class DepotHandoverReport(BaseModel):
    """Complete deterministic + AI end-of-shift Depot Handover package."""

    generated_at: str
    depot_name: str
    route_code: str
    pos_id: str
    tickets_issued: int
    voided_tickets: int
    void_rate_pct: float
    cash_to_deposit_inr: int
    upi_settled_inr: int
    total_revenue_inr: int
    shakti_passes_count: int
    shakti_govt_claim_inr: int
    risk_gate: AuditRiskGate
    brief_model: str
    brief: BilingualHandoverBrief


def _compute_deterministic_metrics() -> dict[str, int | float | str]:
    """Compute exact financial reconciliation and Shakti Govt reimbursement value."""
    s = shift_ledger.summary()
    all_recent = shift_ledger.list_recent(limit=100)
    voided_count = sum(1 for t in all_recent if t.voided)
    total_attempts = max(1, s.tickets_issued + voided_count)
    void_rate_pct = round((voided_count / total_attempts) * 100.0, 1)

    # Shakti reimbursement value: baseline 13 passes @ ₹20 avg + live issued Shakti passes by stage
    live_shakti_value = sum(
        t.shakti_pass_count * _stage_adult_fare(t.stages_traveled, "ordinary_express")
        for t in all_recent
        if not t.voided and t.shakti_pass_count > 0
    )
    shakti_govt_claim_inr = (13 * 20) + live_shakti_value

    return {
        "route_code": s.route_code,
        "pos_id": s.pos_id,
        "tickets_issued": s.tickets_issued,
        "voided_tickets": voided_count,
        "void_rate_pct": void_rate_pct,
        "cash_to_deposit_inr": s.cash_collected,
        "upi_settled_inr": s.upi_collected,
        "total_revenue_inr": s.cash_collected + s.upi_collected,
        "shakti_passes_count": s.shakti_passes,
        "shakti_govt_claim_inr": shakti_govt_claim_inr,
    }


async def generate_depot_handover_report(
    depot_name: str = "BMTC Depot-27 (HSR / ORR)",
) -> DepotHandoverReport:
    """Generate a deterministic + Decisions API + Gemini 4 Neon Depot Handover report."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    metrics = _compute_deterministic_metrics()

    log_function_call(
        "generate_depot_handover_report",
        params={"depot_name": depot_name, **metrics},
        secret_values=secret_tuple,
    )

    metrics_text = (
        f"Depot: {depot_name} | Route: {metrics['route_code']} | POS: {metrics['pos_id']}\n"
        f"Tickets Issued: {metrics['tickets_issued']} | Voided Tickets: {metrics['voided_tickets']} "
        f"(Void Rate: {metrics['void_rate_pct']}%)\n"
        f"Cash to Deposit: ₹{metrics['cash_to_deposit_inr']} | UPI Settled: ₹{metrics['upi_settled_inr']} | "
        f"Total Collected Revenue: ₹{metrics['total_revenue_inr']}\n"
        f"Karnataka Shakti Free Passes: {metrics['shakti_passes_count']} "
        f"(Estimated Govt Reimbursement Claim: ₹{metrics['shakti_govt_claim_inr']})"
    )

    # 1. Calibrated anomaly & sign-off gate via gemini-decision-1 (v1beta)
    decision_model = MODEL_IDS["decisions"]
    beta_client = get_beta_genai_client()
    decision = await beta_client.aio.decisions.create(
        model=decision_model,
        input=metrics_text,
        questions={
            "has_audit_anomaly": {
                "type": "noul",
                "instructions": (
                    "Does this BMTC conductor shift show an unusual void rate (>= 5% or >= 3 voided tickets) "
                    "or anomaly requiring Depot Manager manual review?"
                ),
            },
            "handover_status": {
                "type": "choice",
                "instructions": "Select the appropriate depot cash-counter handover routing.",
                "criteria": {
                    "clear_for_signoff": "Normal void rate (<5%), clean cash/UPI/Shakti counts; clear for standard cashier sign-off.",
                    "depot_manager_review": "Elevated voids or unusual pattern; route to Depot Manager for quick supervisor sign-off.",
                    "other": "Incomplete or unreadable shift data.",
                },
            },
            "audit_risk": {
                "type": "score",
                "instructions": "Rate the financial audit risk level of this conductor shift.",
                "criteria": [
                    "Clean shift — zero or minimal voids, ready for express cash drop.",
                    "Minor notes — routine cashier glance recommended.",
                    "High void/discrepancy risk — supervisor sign-off required.",
                ],
            },
        },
    )

    anom_ans = decision.answers["has_audit_anomaly"]
    status_ans = decision.answers["handover_status"]
    risk_ans = decision.answers["audit_risk"]

    anom_prob = float(getattr(anom_ans, "noul", 0.0) or 0.0)
    raw_choice = str(getattr(status_ans, "choice", "clear_for_signoff") or "clear_for_signoff")
    handover_status: Literal["clear_for_signoff", "depot_manager_review", "other"] = (
        raw_choice if raw_choice in ("clear_for_signoff", "depot_manager_review", "other") else "clear_for_signoff"
    )
    conf = float(getattr(status_ans, "confidence", 0.90) or 0.90)
    risk_score = float(getattr(risk_ans, "score", 0.1) or 0.1)

    requires_mgr = (
        handover_status != "clear_for_signoff"
        or anom_prob >= 0.50
        or int(metrics["voided_tickets"]) >= 3
    )

    risk_gate = AuditRiskGate(
        model=decision_model,
        handover_status="depot_manager_review" if requires_mgr else "clear_for_signoff",
        confidence_pct=max(1, min(99, int(round(conf * 100)))),
        anomaly_prob=round(anom_prob, 3),
        risk_score=round(risk_score, 3),
        requires_manager_review=requires_mgr,
    )

    log_genai_call(
        operation="decisions.create.depot_audit",
        model=decision_model,
        params={"depot_name": depot_name},
        output=risk_gate.model_dump(),
        secret_values=secret_tuple,
    )

    # 2. Bilingual English + Kannada handover brief (fast structured output)
    brief_model = MODEL_IDS["text_fast_lite"]
    v1_client = get_genai_client()
    response = await asyncio.wait_for(
        v1_client.aio.models.generate_content(
            model=brief_model,
            contents=f"{metrics_text}\nAudit Gate: {risk_gate.handover_status} (requires_manager_review={requires_mgr})",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are NammaTicket Depot Reconciliation Assistant for BMTC Bengaluru. "
                    "Use ONLY the exact rupee and ticket figures provided—never alter any numbers. "
                    "Return a concise English summary, a natural Kannada (ಕನ್ನಡ) summary, and 3 short checklist items."
                ),
                response_mime_type="application/json",
                response_schema=BilingualHandoverBrief,
            ),
        ),
        timeout=12.0,
    )

    brief = BilingualHandoverBrief.model_validate_json((response.text or "").strip())

    log_genai_call(
        operation="interactions.create.depot_brief",
        model=brief_model,
        params={"depot_name": depot_name},
        output=brief.model_dump(),
        secret_values=secret_tuple,
    )

    return DepotHandoverReport(
        generated_at=datetime.now().strftime("%d %b %Y · %I:%M %p"),
        depot_name=depot_name,
        route_code=str(metrics["route_code"]),
        pos_id=str(metrics["pos_id"]),
        tickets_issued=int(metrics["tickets_issued"]),
        voided_tickets=int(metrics["voided_tickets"]),
        void_rate_pct=float(metrics["void_rate_pct"]),
        cash_to_deposit_inr=int(metrics["cash_to_deposit_inr"]),
        upi_settled_inr=int(metrics["upi_settled_inr"]),
        total_revenue_inr=int(metrics["total_revenue_inr"]),
        shakti_passes_count=int(metrics["shakti_passes_count"]),
        shakti_govt_claim_inr=int(metrics["shakti_govt_claim_inr"]),
        risk_gate=risk_gate,
        brief_model=brief_model,
        brief=brief,
    )
