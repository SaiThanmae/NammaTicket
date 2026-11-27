"""Ticketing Copilot API endpoints for BMTC Route 500D.

Feature & Use Cases:
- `GET /api/route` returns BMTC 500D stages, live shift pulse metrics, and
  recent issued tickets.
- `POST /api/tickets/parse` runs Gemini 4 Hydrogen + Gemini Decision 1 +
  deterministic fare calculation on spoken/typed multilingual utterances.
- `POST /api/tickets/resolve` updates a pending ticket after conductor
  disambiguation or manual fare/passenger edits.
- `POST /api/tickets/issue` records a human-confirmed ticket into the shift
  ledger (enforcing human-in-the-loop control over money).
- `POST /api/tickets/{ticket_id}/void` voids an issued ticket in the audit list.
"""

from typing import Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from app.core.genai_clients import GeminiConfigError
from app.services.fare_service import (
    FareBreakdown,
    IssuedTicket,
    RouteMeta,
    RouteStage,
    ShiftSummary,
    calculate_fare,
    get_active_route,
    get_all_stages,
    list_routes,
    shift_ledger,
)
from app.services.ticket_agent_service import TicketParseResult, parse_voice_ticket_request

router = APIRouter(prefix="/api", tags=["NammaTicket Copilot"])


class RouteStateResponse(BaseModel):
    """Initial and live cockpit state for the active BMTC route."""

    active_route: RouteMeta
    available_routes: list[RouteMeta]
    stages: list[RouteStage]
    boardings_by_stage: dict[str, int]
    shift: ShiftSummary
    recent_tickets: list[IssuedTicket]


class SelectRouteRequest(BaseModel):
    """Payload to switch the active BMTC route (500D, 335E, KIA-7A)."""

    route_code: str = Field(..., min_length=2, max_length=16)


class ParseVoiceRequest(BaseModel):
    """Multilingual conductor/passenger voice transcript to parse."""

    transcript: str = Field(..., min_length=1, max_length=500)
    boarding_stage_id: str = Field(default="agara_junction")
    speak_reply: bool = Field(default=False)

    @field_validator("transcript")
    @classmethod
    def strip_and_validate(cls, value: str) -> str:
        """Reject whitespace-only transcripts."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Transcript must not be empty.")
        return cleaned


class ResolveTicketRequest(BaseModel):
    """Manual disambiguation or edit payload for a pending ticket."""

    boarding_stage_id: str
    destination_stage_id: str
    adult_count: int = Field(default=1, ge=0, le=20)
    child_count: int = Field(default=0, ge=0, le=20)
    shakti_pass_count: int = Field(default=0, ge=0, le=20)
    payment_method: Literal["cash", "upi"] = "cash"
    cash_tendered: int | None = Field(default=None, ge=0, le=5000)


class IssueTicketRequest(ResolveTicketRequest):
    """Explicit conductor-confirmed ticket issuance payload."""

    confidence_pct: int = Field(default=96, ge=1, le=100)


class IssueTicketResponse(BaseModel):
    """Response returned after issuing or voiding a ticket."""

    ticket: IssuedTicket
    shift: ShiftSummary
    recent_tickets: list[IssuedTicket]


def _build_route_state() -> RouteStateResponse:
    """Assemble full active route state for the conductor cockpit."""
    cfg = get_active_route()
    active_meta = RouteMeta(
        route_code=cfg.route_code,
        title=cfg.title,
        subtitle=cfg.subtitle,
        trip_code=cfg.trip_code,
        bus_tier=cfg.bus_tier,
        shakti_eligible=cfg.shakti_eligible,
        stage_count=len(cfg.stages),
        default_boarding_stage_id=cfg.default_boarding_stage_id,
        default_destination_stage_id=cfg.default_destination_stage_id,
    )
    return RouteStateResponse(
        active_route=active_meta,
        available_routes=list_routes(),
        stages=get_all_stages(cfg.route_code),
        boardings_by_stage=shift_ledger.boardings_map(),
        shift=shift_ledger.summary(),
        recent_tickets=shift_ledger.list_recent(),
    )


@router.get("/route", response_model=RouteStateResponse)
def get_route_state() -> RouteStateResponse:
    """Return active BMTC route stages, available routes, shift summary, and recent tickets."""
    return _build_route_state()


@router.post("/route/select", response_model=RouteStateResponse)
def select_active_route(payload: SelectRouteRequest) -> RouteStateResponse:
    """Switch the active BMTC route (500D, 335E, or KIA-7A) and return updated state."""
    try:
        shift_ledger.set_active_route(payload.route_code)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return _build_route_state()


@router.post("/tickets/parse", response_model=TicketParseResult)
async def parse_ticket_utterance(payload: ParseVoiceRequest) -> TicketParseResult:
    """Parse a voice transcript via Gemini 4 Hydrogen + Decisions API + Fare Engine."""
    try:
        return await parse_voice_ticket_request(
            transcript=payload.transcript,
            boarding_stage_id=payload.boarding_stage_id,
            speak_reply=payload.speak_reply,
        )
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Ticketing AI pipeline error: {type(exc).__name__}",
        ) from exc


@router.post("/tickets/resolve", response_model=FareBreakdown)
def resolve_ticket_draft(payload: ResolveTicketRequest) -> FareBreakdown:
    """Recalculate deterministic BMTC fare after conductor stop selection or edit."""
    try:
        return calculate_fare(
            boarding_stage_id=payload.boarding_stage_id,
            destination_stage_id=payload.destination_stage_id,
            adult_count=payload.adult_count,
            child_count=payload.child_count,
            shakti_pass_count=payload.shakti_pass_count,
            payment_method=payload.payment_method,
            cash_tendered=payload.cash_tendered,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/tickets/issue", response_model=IssueTicketResponse)
def issue_confirmed_ticket(payload: IssueTicketRequest) -> IssueTicketResponse:
    """Finalize and record a conductor-confirmed ticket into the shift ledger."""
    try:
        fare = calculate_fare(
            boarding_stage_id=payload.boarding_stage_id,
            destination_stage_id=payload.destination_stage_id,
            adult_count=payload.adult_count,
            child_count=payload.child_count,
            shakti_pass_count=payload.shakti_pass_count,
            payment_method=payload.payment_method,
            cash_tendered=payload.cash_tendered,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    ticket = shift_ledger.issue(fare=fare, confidence_pct=payload.confidence_pct)
    return IssueTicketResponse(
        ticket=ticket,
        shift=shift_ledger.summary(),
        recent_tickets=shift_ledger.list_recent(),
    )


@router.post("/tickets/{ticket_id}/void", response_model=IssueTicketResponse)
def void_issued_ticket(ticket_id: str) -> IssueTicketResponse:
    """Void an issued ticket and return updated shift totals."""
    try:
        ticket = shift_ledger.void(ticket_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return IssueTicketResponse(
        ticket=ticket,
        shift=shift_ledger.summary(),
        recent_tickets=shift_ledger.list_recent(),
    )
