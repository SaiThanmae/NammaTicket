"""Multimodal audio understanding, Gemini 3.8 TTS, and Gemini 3.8 Live bridge.

Feature & Use Cases:
- `parse_audio_ticket_request`: Accepts raw browser `MediaRecorder` audio
  (`audio/webm`, `audio/mp4`, `audio/ogg`, `audio/wav`, `audio/mp3`), uses
  `gemini-4-hydrogen` inline audio understanding + structured output to extract
  both the verbatim multilingual transcript and structured BMTC ticket fields,
  runs `gemini-decision-1` calibrated gating, and calculates deterministic fares.
- `synthesize_conductor_speech`: Uses `gemini-3.8-flash-lite-tts` (`v1beta`
  Interactions API, unary `audio/wav`) with `speech_metadata` annotations to
  speak crisp, low-latency fare/change confirmations back to the conductor.
- `build_spoken_confirmation`: Formats concise, natural spoken replies for both
  auto-ready tickets and ambiguous disambiguation prompts.
"""

import asyncio
import base64

from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.genai_clients import get_beta_genai_client, get_genai_client
from app.core.logging_utils import log_function_call, log_genai_call
from app.core.models import MODEL_IDS
from app.services.fare_service import (
    FareBreakdown,
    build_disambiguation_options,
    calculate_fare,
    get_all_stages,
    get_stage,
)
from app.services.ticket_agent_service import (
    DecisionGateResult,
    ParsedTicketOrder,
    TicketParseResult,
    _gate_with_decisions_api,
    _stage_catalog_text,
)

SUPPORTED_INLINE_AUDIO_MIMES: dict[str, str] = {
    "audio/webm": "audio/webm",
    "audio/ogg": "audio/ogg",
    "audio/wav": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/mp3": "audio/mp3",
    "audio/mpeg": "audio/mpeg",
    "audio/mp4": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/aac": "audio/aac",
    "audio/flac": "audio/flac",
}


class AudioParsedTicketOrder(ParsedTicketOrder):
    """Structured ticket intent + verbatim transcript extracted from raw audio."""

    transcript: str = Field(
        description="Verbatim romanized or native transcript of what the conductor/passenger said."
    )


def normalize_audio_mime(mime_type: str) -> str:
    """Strip codec parameters (e.g. 'audio/webm;codecs=opus') to canonical MIME."""
    base = (mime_type or "audio/webm").split(";")[0].strip().lower()
    return SUPPORTED_INLINE_AUDIO_MIMES.get(base, "audio/webm")


def build_spoken_confirmation(
    fare: FareBreakdown,
    gate: DecisionGateResult,
    options_summary: list[tuple[str, int]] | None = None,
) -> str:
    """Build a brisk, glance-free spoken summary for the bus conductor."""
    if gate.requires_disambiguation_sheet and options_summary:
        choices_str = ", or ".join(
            f"{name} {price} rupees" for name, price in options_summary[:2]
        )
        return f"Verify stop: {choices_str}."

    parts: list[str] = []
    if fare.adult_count:
        parts.append(f"{fare.adult_count} adult")
    if fare.child_count:
        parts.append(f"{fare.child_count} half")
    if fare.shakti_pass_count:
        parts.append(f"{fare.shakti_pass_count} Shakti free pass")
    pax_text = ", ".join(parts) or "1 ticket"

    dest_name = fare.destination_stage.name
    if fare.total_fare == 0:
        return f"{pax_text} to {dest_name}. Zero fare, check ID."
    if fare.payment_method == "upi":
        return f"{pax_text} to {dest_name}. Collect {fare.total_fare} rupees on U P I."
    if fare.cash_tendered and fare.change_due is not None and fare.cash_tendered >= fare.total_fare:
        return (
            f"{pax_text} to {dest_name}. Total {fare.total_fare} rupees, "
            f"return {fare.change_due} rupees."
        )
    return f"{pax_text} to {dest_name}. Collect {fare.total_fare} rupees."


async def synthesize_conductor_speech(text: str) -> tuple[str, str]:
    """Synthesize WAV speech via gemini-3.8-flash-lite-tts; returns (mime_type, base64_wav)."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    tts_model = MODEL_IDS["tts_fast"]

    log_function_call(
        "synthesize_conductor_speech",
        params={"model": tts_model, "text": text},
        secret_values=secret_tuple,
    )

    beta_client = get_beta_genai_client()
    interaction = await beta_client.aio.interactions.create(
        model=tts_model,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": "clear, brisk, confident Indian transit copilot",
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [
                {"voice": "Kore"},
            ]
        },
    )

    output_audio = getattr(interaction, "output_audio", None)
    audio_b64 = getattr(output_audio, "data", None) or ""
    mime_type = getattr(output_audio, "mime_type", None) or "audio/wav"

    log_genai_call(
        operation="interactions.create.tts",
        model=tts_model,
        params={"text": text},
        output={"mime_type": mime_type, "data": audio_b64},
        secret_values=secret_tuple,
    )
    return mime_type, audio_b64


async def parse_audio_ticket_request(
    audio_base64: str,
    mime_type: str = "audio/webm",
    boarding_stage_id: str = "agara_junction",
    speak_reply: bool = True,
) -> TicketParseResult:
    """Parse raw conductor/passenger audio end-to-end with Gemini 4 + Decision 1 + TTS."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    clean_mime = normalize_audio_mime(mime_type)
    model_id = MODEL_IDS["fast_workhorse"]
    boarding = get_stage(boarding_stage_id)

    log_function_call(
        "parse_audio_ticket_request",
        params={
            "mime_type": clean_mime,
            "boarding_stage_id": boarding_stage_id,
            "speak_reply": speak_reply,
            "data": audio_base64,
        },
        secret_values=secret_tuple,
    )

    system_instruction = (
        "You are NammaTicket, a multimodal audio ticketing parser for BMTC bus conductors "
        "using a close-range Push-to-Talk microphone in a noisy Bengaluru bus.\n"
        "FOCUS ONLY on the closest, loudest primary speaker (the conductor) and ignore quieter "
        "background passenger chatter or engine noise. If overlapping voices still create conflicting "
        "destinations, include all plausible stage_ids in candidate_stage_ids so the conductor can tap to confirm.\n"
        "Transcribe the conductor's utterance into `transcript` AND extract the structured ticket order.\n"
        "Understand Kannada (ondu=1, erdu/eradu=2, mooru=3, naalku=4, nota=note/rupees, half=child), "
        "Hindi (ek=1, do=2, teen=3), Tamil, Telugu, and English.\n"
        "Shakti / ladies free / Shakti pass means shakti_pass_count (free ₹0 govt-reimbursed ticket).\n"
        "If the speaker says generic 'Marathahalli' without specifying Bridge vs Spice Garden, "
        "include both 'marathahalli_bridge' and 'spice_garden' in candidate_stage_ids.\n"
        "Only pick stage_ids from:\n"
        f"{_stage_catalog_text()}"
    )

    prompt_text = (
        f"Current boarding stage: {boarding.name} (stage_id='{boarding.stage_id}', "
        f"Stage {boarding.stage_number:02d}). Transcribe the audio clip and extract the ticket fields."
    )

    client = get_genai_client()
    audio_bytes = base64.b64decode(audio_base64)
    model_id = MODEL_IDS["text_fast_lite"]
    response = await asyncio.wait_for(
        client.aio.models.generate_content(
            model=model_id,
            contents=[
                prompt_text,
                types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime),
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=AudioParsedTicketOrder,
            ),
        ),
        timeout=15.0,
    )

    raw_text = (response.text or "").strip()
    parsed = AudioParsedTicketOrder.model_validate_json(raw_text)

    valid_ids = {s.stage_id for s in get_all_stages()}
    if parsed.destination_stage_id not in valid_ids:
        parsed.destination_stage_id = "marathahalli_bridge"
    parsed.candidate_stage_ids = [
        sid for sid in parsed.candidate_stage_ids if sid in valid_ids
    ]
    if parsed.destination_stage_id not in parsed.candidate_stage_ids:
        parsed.candidate_stage_ids.insert(0, parsed.destination_stage_id)
    if parsed.adult_count == 0 and parsed.child_count == 0 and parsed.shakti_pass_count == 0:
        parsed.adult_count = 1

    transcript = parsed.transcript.strip() or f"Ticket to {parsed.destination_stage_id}"

    log_genai_call(
        operation="interactions.create.audio_parse",
        model=model_id,
        params={"boarding_stage_id": boarding_stage_id, "mime_type": clean_mime},
        output=parsed.model_dump(),
        secret_values=secret_tuple,
    )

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
            # Degrade gracefully so ticket parsing still succeeds if TTS quota/network hiccups
            tts_mime, tts_b64 = None, None

    return TicketParseResult(
        transcript=transcript,
        detected_language=parsed.detected_language,
        parser_model=model_id,
        decision_gate=gate,
        fare_breakdown=fare,
        disambiguation_options=options,
        clarification_prompt=parsed.clarification_prompt,
        spoken_reply_text=spoken_text,
        tts_audio_base64=tts_b64 or None,
        tts_mime_type=tts_mime,
    )


class PassengerTranslation(BaseModel):
    """Structured transit-aware passenger translation with romanized reading."""

    source_language: str = Field(description="Detected input language.")
    target_language: str = Field(description="Target language requested.")
    translated_text: str = Field(description="Natural, polite translation in target language script.")
    romanized_text: str = Field(description="Easy-to-read Latin/English phonetic pronunciation.")


class PassengerTranslationResponse(PassengerTranslation):
    """Full translation response including optional Gemini 3.8 TTS audio."""

    model: str
    tts_audio_base64: str | None = None
    tts_mime_type: str | None = None


async def translate_passenger_message(
    text: str,
    target_language: str = "Hindi",
    speak_reply: bool = True,
) -> PassengerTranslationResponse:
    """Translate conductor/passenger transit guidance via gemini-4-hydrogen + 3.8 TTS."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    model_id = MODEL_IDS["fast_workhorse"]

    log_function_call(
        "translate_passenger_message",
        params={"target_language": target_language, "text": text},
        secret_values=secret_tuple,
    )

    model_id = MODEL_IDS["text_fast_lite"]
    client = get_genai_client()
    response = await asyncio.wait_for(
        client.aio.models.generate_content(
            model=model_id,
            contents=f"Target language: {target_language}\nMessage: \"{text}\"",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a polite Bengaluru BMTC bus conductor translator. "
                    "Translate the message accurately into the requested target language while keeping "
                    "BMTC route numbers (500D, 335E, KIA-7A), Bengaluru stop names, and rupee amounts accurate. "
                    "Keep it short and clear for a noisy bus."
                ),
                response_mime_type="application/json",
                response_schema=PassengerTranslation,
            ),
        ),
        timeout=12.0,
    )

    parsed = PassengerTranslation.model_validate_json((response.text or "").strip())
    log_genai_call(
        operation="interactions.create.translate",
        model=model_id,
        params={"target_language": target_language},
        output=parsed.model_dump(),
        secret_values=secret_tuple,
    )

    tts_mime: str | None = None
    tts_b64: str | None = None
    if speak_reply and parsed.translated_text:
        try:
            tts_mime, tts_b64 = await synthesize_conductor_speech(parsed.translated_text)
        except Exception:
            tts_mime, tts_b64 = None, None

    return PassengerTranslationResponse(
        model=model_id,
        source_language=parsed.source_language,
        target_language=parsed.target_language,
        translated_text=parsed.translated_text,
        romanized_text=parsed.romanized_text,
        tts_audio_base64=tts_b64 or None,
        tts_mime_type=tts_mime,
    )


def build_live_connect_config(boarding_stage_id: str = "agara_junction") -> types.LiveConnectConfig:
    """Build Gemini 3.8 Live WebSocket config with non-blocking audio + transcriptions."""
    boarding = get_stage(boarding_stage_id)
    instruction = (
        "You are NammaTicket Live Voice Copilot for BMTC Route 500D bus conductors in Bengaluru. "
        f"Current boarding stop: {boarding.name}. "
        "Keep spoken replies under 12 words, crisp and helpful across Kannada, Hindi, and English."
    )
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=types.Content(parts=[types.Part(text=instruction)]),
    )
