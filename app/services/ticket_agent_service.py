"""Multi-model Gemini 4 + Decisions API ticketing copilot service.

Feature & Use Cases:
- Step 1 (Gemini 4 Hydrogen via Interactions API + Pydantic `response_format`):
  Parses multilingual (Kannada, English, Hindi, Tamil, Telugu) spoken bus
  ticketing requests into structured stop IDs, passenger counts, Shakti free
  pass counts, and cash tendered.
- Step 2 (Gemini Decision 1 via `v1beta` Decisions API):
  Evaluates calibrated probabilities & confidence in one zero-output-token pass
  to decide whether the draft is ready for 1-tap conductor confirmation or must
  open the Voice Disambiguation Sheet (`clarify_stop` / `verify_pass`).
- Step 3 (Deterministic Fare Engine):
  Computes exact BMTC fare, stage count, distance, and return change without
  letting an LLM do arithmetic.
"""

import asyncio
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.genai_clients import get_beta_genai_client, get_genai_client
from app.core.logging_utils import log_function_call, log_genai_call
from app.core.models import MODEL_IDS
from app.services.fare_service import (
    DisambiguationOption,
    FareBreakdown,
    build_disambiguation_options,
    calculate_fare,
    get_active_route,
    get_all_stages,
    get_stage,
)


class ParsedTicketOrder(BaseModel):
    """Structured ticket intent extracted by Gemini 4 Hydrogen."""

    destination_stage_id: str = Field(
        description="Best-matching canonical stage_id from the BMTC 500D stage list."
    )
    candidate_stage_ids: list[str] = Field(
        default_factory=list,
        description="Up to 3 plausible destination stage_ids if the utterance is ambiguous (e.g., Marathahalli -> marathahalli_bridge and spice_garden).",
    )
    adult_count: int = Field(default=1, ge=0, le=20, description="Number of full/adult paid tickets.")
    child_count: int = Field(default=0, ge=0, le=20, description="Number of half/child paid tickets.")
    shakti_pass_count: int = Field(
        default=0,
        ge=0,
        le=20,
        description="Number of Karnataka Shakti scheme free women passes (₹0).",
    )
    payment_method: Literal["cash", "upi"] = Field(
        default="cash",
        description="Payment mode: 'cash' or 'upi'.",
    )
    cash_tendered: int | None = Field(
        default=None,
        description="Cash note given by passenger in INR (e.g., 50, 100, 200, 500), or null if not mentioned.",
    )
    detected_language: str = Field(
        default="Kannada + English Mix",
        description="Human-readable language mix detected (e.g., 'Kannada + English Mix', 'Hindi + English', 'English').",
    )
    clarification_prompt: str | None = Field(
        default=None,
        description="Short question for the conductor if destination or pass needs verification.",
    )


class DecisionGateResult(BaseModel):
    """Calibrated routing & confidence output from gemini-decision-1."""

    model: str
    route_action: str
    confidence: float
    confidence_pct: int
    needs_disambiguation_prob: float
    needs_pass_check_prob: float
    crosstalk_prob: float = 0.0
    requires_disambiguation_sheet: bool
    reason: str


class TicketParseResult(BaseModel):
    """Complete copilot response returned to the conductor UI."""

    transcript: str
    detected_language: str
    parser_model: str
    decision_gate: DecisionGateResult
    fare_breakdown: FareBreakdown
    disambiguation_options: list[DisambiguationOption] = Field(default_factory=list)
    clarification_prompt: str | None = None
    spoken_reply_text: str | None = None
    tts_audio_base64: str | None = None
    tts_mime_type: str | None = None


def _stage_catalog_text() -> str:
    """Format BMTC 500D stages into a compact reference list for Gemini prompts."""
    lines = []
    for stage in get_all_stages():
        aliases = ", ".join(stage.aliases)
        lines.append(
            f"- stage_id='{stage.stage_id}' | Stage {stage.stage_number:02d}: {stage.name} "
            f"({stage.distance_km} km, {stage.landmark}) | aliases: {aliases}"
        )
    return "\n".join(lines)


async def _parse_with_gemini_4(
    transcript: str,
    boarding_stage_id: str,
) -> tuple[str, ParsedTicketOrder]:
    """Parse a multilingual voice transcript using sub-second structured output."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    model_id = MODEL_IDS["text_fast_lite"]
    boarding = get_stage(boarding_stage_id)

    route_cfg = get_active_route()
    shakti_rule = (
        "Shakti / ladies free / Shakti pass means shakti_pass_count (free ₹0 govt-reimbursed ticket)."
        if route_cfg.shakti_eligible
        else "IMPORTANT: This is an AC Vayu Vajra bus where Shakti free pass is NOT eligible; count all adult passengers as adult_count."
    )
    system_instruction = (
        f"You are NammaTicket, a voice ticketing parser for BMTC Route {route_cfg.route_code} ({route_cfg.title}) "
        "bus conductors in Bengaluru, India.\n"
        "Understand Kannada (ondu=1, erdu/eradu=2, mooru=3, naalku=4, nota=note/rupees, half=child), "
        "Hindi (ek=1, do=2, teen=3), Tamil, Telugu, and English code-mixed speech.\n"
        f"{shakti_rule}\n"
        "If the passenger only says 'Marathahalli' on 500D without specifying Bridge vs Spice Garden, "
        "include both 'marathahalli_bridge' and 'spice_garden' in candidate_stage_ids.\n"
        "If no passengers are explicitly counted, default to adult_count=1 unless only Shakti pass was requested.\n"
        "Only pick stage_ids from the official list below:\n"
        f"{_stage_catalog_text()}"
    )

    user_prompt = (
        f"Current boarding stage: {boarding.name} (stage_id='{boarding.stage_id}', Stage {boarding.stage_number:02d}).\n"
        f"Spoken utterance: \"{transcript}\""
    )

    client = get_genai_client()
    response = await asyncio.wait_for(
        client.aio.models.generate_content(
            model=model_id,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=ParsedTicketOrder,
            ),
        ),
        timeout=12.0,
    )

    raw_text = (response.text or "").strip()
    parsed = ParsedTicketOrder.model_validate_json(raw_text)

    # Ensure valid canonical stage_ids for the active route
    valid_ids = {s.stage_id for s in get_all_stages()}
    if parsed.destination_stage_id not in valid_ids:
        parsed.destination_stage_id = route_cfg.default_destination_stage_id
    parsed.candidate_stage_ids = [
        sid for sid in parsed.candidate_stage_ids if sid in valid_ids
    ]
    if parsed.destination_stage_id not in parsed.candidate_stage_ids:
        parsed.candidate_stage_ids.insert(0, parsed.destination_stage_id)

    if parsed.adult_count == 0 and parsed.child_count == 0 and parsed.shakti_pass_count == 0:
        parsed.adult_count = 1

    log_genai_call(
        operation="models.generate_content.parse",
        model=model_id,
        params={"boarding_stage_id": boarding_stage_id, "transcript": transcript},
        output=parsed.model_dump(),
        secret_values=secret_tuple,
    )
    return model_id, parsed


async def _gate_with_decisions_api(
    transcript: str,
    boarding_stage_id: str,
    parsed: ParsedTicketOrder,
) -> DecisionGateResult:
    """Run calibrated confidence gating via gemini-decision-1 (v1beta Decisions API)."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    decision_model = MODEL_IDS["decisions"]
    threshold = settings.decision_confidence_threshold

    boarding = get_stage(boarding_stage_id)
    dest = get_stage(parsed.destination_stage_id)
    decision_input = (
        f"Bus Route: BMTC 500D (Silk Board -> Hebbal)\n"
        f"Boarding Stage: {boarding.name} (Stage {boarding.stage_number:02d})\n"
        f"Spoken Request: \"{transcript}\"\n"
        f"Parsed Destination: {dest.name} (candidates: {parsed.candidate_stage_ids})\n"
        f"Passengers: {parsed.adult_count} adult, {parsed.child_count} child/half, "
        f"{parsed.shakti_pass_count} Shakti free pass\n"
        f"Payment: {parsed.payment_method}, Cash Tendered: {parsed.cash_tendered}"
    )

    beta_client = get_beta_genai_client()
    decision = await asyncio.wait_for(
        beta_client.aio.decisions.create(
            model=decision_model,
            input=decision_input,
            timeout=10.0,
            questions={
                "needs_disambiguation": {
                    "type": "noul",
                    "instructions": (
                        "Is the destination stop ambiguous (e.g., generic 'Marathahalli' when "
                        "multiple stops exist like Marathahalli Bridge vs Spice Garden, or unclear/truncated speech)?"
                    ),
                },
                "needs_pass_check": {
                    "type": "noul",
                    "instructions": (
                        "Does this request include a free concession/Shakti pass or half-ticket "
                        "that the conductor should visually verify before issuing?"
                    ),
                },
                "has_crosstalk_or_noise": {
                    "type": "noul",
                    "instructions": (
                        "Does this utterance show background bus cross-talk, overlapping speakers, "
                        "self-correction, or conflicting destination stops/counts?"
                    ),
                },
                "route_action": {
                    "type": "choice",
                    "instructions": "Select the safest workflow action for the bus conductor UI.",
                    "criteria": {
                        "clarify_stop": "Destination stop is ambiguous or truncated; open Voice Disambiguation Sheet so conductor taps the exact stage.",
                        "ready_to_issue": "Destination stop and passenger counts are clear and unambiguous; show Pending Ticket card ready for 1-tap Issue.",
                        "verify_pass": "Stop is clear, but Shakti free pass or child concession needs quick visual ID verification on the Pending Ticket card.",
                        "other": "Utterance is unrelated to bus ticketing or unreadable.",
                    },
                },
            },
        ),
        timeout=12.0,
    )

    ambig_ans = decision.answers["needs_disambiguation"]
    pass_ans = decision.answers["needs_pass_check"]
    crosstalk_ans = decision.answers.get("has_crosstalk_or_noise")
    route_ans = decision.answers["route_action"]

    ambig_prob = float(getattr(ambig_ans, "noul", 0.0) or 0.0)
    pass_prob = float(getattr(pass_ans, "noul", 0.0) or 0.0)
    crosstalk_prob = float(getattr(crosstalk_ans, "noul", 0.0) or 0.0) if crosstalk_ans else 0.0
    route_choice = str(getattr(route_ans, "choice", "ready_to_issue") or "ready_to_issue")
    route_conf = float(getattr(route_ans, "confidence", 0.85) or 0.85)

    requires_sheet = (
        route_choice in ("clarify_stop", "other")
        or ambig_prob >= 0.55
        or crosstalk_prob >= 0.55
        or route_conf < threshold
    )

    if crosstalk_prob >= 0.55:
        reason = "Background cross-talk or conflicting stops detected — verify before issuing."
    elif requires_sheet:
        reason = "Ambiguous stop or low confidence — verify destination before issuing."
    elif route_choice == "verify_pass" or pass_prob >= 0.65:
        reason = "Stop clear — verify Shakti/concession visually, then tap Issue Ticket."
    else:
        reason = "High calibrated confidence — ready for 1-tap conductor confirmation."

    gate = DecisionGateResult(
        model=decision_model,
        route_action=route_choice,
        confidence=round(route_conf, 3),
        confidence_pct=max(1, min(99, int(round(route_conf * 100)))),
        needs_disambiguation_prob=round(ambig_prob, 3),
        needs_pass_check_prob=round(pass_prob, 3),
        crosstalk_prob=round(crosstalk_prob, 3),
        requires_disambiguation_sheet=requires_sheet,
        reason=reason,
    )

    log_genai_call(
        operation="decisions.create",
        model=decision_model,
        params={"boarding_stage_id": boarding_stage_id, "transcript": transcript},
        output=gate.model_dump(),
        secret_values=secret_tuple,
    )
    return gate


async def parse_voice_ticket_request(
    transcript: str,
    boarding_stage_id: str = "agara_junction",
    speak_reply: bool = False,
) -> TicketParseResult:
    """Run Gemini 4 Hydrogen + Decisions API + Deterministic Fare Engine end-to-end."""
    log_function_call(
        "parse_voice_ticket_request",
        params={
            "transcript": transcript,
            "boarding_stage_id": boarding_stage_id,
            "speak_reply": speak_reply,
        },
    )

    parser_model, parsed = await _parse_with_gemini_4(
        transcript=transcript,
        boarding_stage_id=boarding_stage_id,
    )

    # Run Decisions API gate; if candidate list has >1 stops, prepare options for the sheet.
    gate = await _gate_with_decisions_api(
        transcript=transcript,
        boarding_stage_id=boarding_stage_id,
        parsed=parsed,
    )

    fare = calculate_fare(
        boarding_stage_id=boarding_stage_id,
        destination_stage_id=parsed.destination_stage_id,
        adult_count=parsed.adult_count,
        child_count=parsed.child_count,
        shakti_pass_count=parsed.shakti_pass_count,
        payment_method=parsed.payment_method,
        cash_tendered=parsed.cash_tendered,
    )

    candidate_ids = list(parsed.candidate_stage_ids)
    if gate.requires_disambiguation_sheet and len(candidate_ids) < 2:
        # Ensure at least two adjacent stops appear in the disambiguation sheet
        dest_num = fare.destination_stage.stage_number
        for stage in get_all_stages():
            if stage.stage_number in (dest_num, dest_num + 1) and stage.stage_id not in candidate_ids:
                candidate_ids.append(stage.stage_id)

    options = build_disambiguation_options(
        boarding_stage_id=boarding_stage_id,
        candidate_stage_ids=candidate_ids[:3],
        adult_count=parsed.adult_count,
        child_count=parsed.child_count,
    )

    from app.services.voice_service import (
        build_spoken_confirmation,
        synthesize_conductor_speech,
    )

    spoken_text = build_spoken_confirmation(
        fare=fare,
        gate=gate,
        options_summary=[(o.name, o.adult_unit_fare) for o in options],
    )
    tts_mime: str | None = None
    tts_b64: str | None = None
    if speak_reply:
        try:
            tts_mime, tts_b64 = await synthesize_conductor_speech(spoken_text)
        except Exception:
            tts_mime, tts_b64 = None, None

    return TicketParseResult(
        transcript=transcript,
        detected_language=parsed.detected_language,
        parser_model=parser_model,
        decision_gate=gate,
        fare_breakdown=fare,
        disambiguation_options=options,
        clarification_prompt=parsed.clarification_prompt,
        spoken_reply_text=spoken_text,
        tts_audio_base64=tts_b64 or None,
        tts_mime_type=tts_mime,
    )
