"""Voice Copilot endpoints: raw audio upload, Gemini 3.8 TTS, and 3.8 Live WS.

Feature & Use Cases:
- `POST /api/voice/parse-audio`: Accepts base64 `MediaRecorder` audio from any
  browser/phone, runs `gemini-4-hydrogen` audio understanding + `gemini-decision-1`
  confidence gate + deterministic BMTC fare engine + optional `gemini-3.8-flash-lite-tts`
  WAV spoken reply.
- `POST /api/voice/tts`: Standalone `gemini-3.8-flash-lite-tts` speech synthesis
  for replaying conductor prompts or ticket confirmations.
- `WS /api/voice/live`: Bidirectional WebSocket bridge to `gemini-3.8-live`
  supporting 16 kHz PCM input, 24 kHz PCM output, and live transcriptions.
"""

import asyncio
import base64

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, status
from google.genai import types
from pydantic import BaseModel, Field

from app.core.genai_clients import GeminiConfigError, get_genai_client
from app.core.models import MODEL_IDS
from app.services.ticket_agent_service import TicketParseResult
from app.services.voice_service import (
    PassengerTranslationResponse,
    build_live_connect_config,
    parse_audio_ticket_request,
    synthesize_conductor_speech,
    translate_passenger_message,
)

router = APIRouter(prefix="/api/voice", tags=["Voice & Gemini Live"])


class AudioParseRequest(BaseModel):
    """Base64-encoded audio recording from browser MediaRecorder."""

    audio_base64: str = Field(..., min_length=8, description="Base64 audio bytes (no data: prefix).")
    mime_type: str = Field(default="audio/webm", description="Browser audio MIME type.")
    boarding_stage_id: str = Field(default="agara_junction")
    speak_reply: bool = Field(default=True)


class TTSRequest(BaseModel):
    """Text to synthesize into WAV audio via gemini-3.8-flash-lite-tts."""

    text: str = Field(..., min_length=1, max_length=400)


class TTSResponse(BaseModel):
    """Synthesized WAV audio payload."""

    model: str
    mime_type: str
    audio_base64: str


@router.post("/parse-audio", response_model=TicketParseResult)
async def parse_recorded_audio(payload: AudioParseRequest) -> TicketParseResult:
    """Understand spoken multilingual bus request directly from recorded audio."""
    cleaned_b64 = payload.audio_base64.split(",")[-1].strip()
    try:
        return await parse_audio_ticket_request(
            audio_base64=cleaned_b64,
            mime_type=payload.mime_type,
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
            detail=f"Voice AI pipeline error: {type(exc).__name__}",
        ) from exc


@router.post("/tts", response_model=TTSResponse)
async def create_tts_speech(payload: TTSRequest) -> TTSResponse:
    """Synthesize spoken conductor confirmation via gemini-3.8-flash-lite-tts."""
    try:
        mime_type, audio_b64 = await synthesize_conductor_speech(payload.text.strip())
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini TTS error: {type(exc).__name__}",
        ) from exc

    if not audio_b64:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Gemini TTS returned empty audio.",
        )

    return TTSResponse(
        model=MODEL_IDS["tts_fast"],
        mime_type=mime_type,
        audio_base64=audio_b64,
    )


class TranslateRequest(BaseModel):
    """Conductor/passenger message to translate and speak aloud."""

    text: str = Field(..., min_length=1, max_length=400)
    target_language: str = Field(default="Hindi", min_length=2, max_length=40)
    speak_reply: bool = Field(default=True)


@router.post("/translate", response_model=PassengerTranslationResponse)
async def translate_passenger_endpoint(payload: TranslateRequest) -> PassengerTranslationResponse:
    """Translate a bus announcement or passenger query and speak it via Gemini 3.8 TTS."""
    try:
        return await translate_passenger_message(
            text=payload.text.strip(),
            target_language=payload.target_language.strip(),
            speak_reply=payload.speak_reply,
        )
    except GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Translation error: {type(exc).__name__}",
        ) from exc


@router.websocket("/live")
async def gemini_live_websocket(
    websocket: WebSocket,
    boarding_stage_id: str = "agara_junction",
) -> None:
    """Bidirectional WebSocket relay to gemini-3.8-live keeping API key server-side."""
    await websocket.accept()
    try:
        client = get_genai_client()
        config = build_live_connect_config(boarding_stage_id=boarding_stage_id)
    except GeminiConfigError as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=1011)
        return

    live_model = MODEL_IDS["live_voice_vision"]
    try:
        async with client.aio.live.connect(model=live_model, config=config) as session:
            await websocket.send_json({"type": "connected", "model": live_model})

            async def client_to_gemini() -> None:
                while True:
                    msg = await websocket.receive_json()
                    kind = msg.get("type")
                    if kind == "audio" and msg.get("data"):
                        pcm_bytes = base64.b64decode(msg["data"])
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                        )
                    elif kind == "audio_end":
                        await session.send_realtime_input(audio_stream_end=True)
                    elif kind == "text" and msg.get("text"):
                        await session.send_realtime_input(text=str(msg["text"]))

            async def gemini_to_client() -> None:
                async for response in session.receive():
                    content = response.server_content
                    if not content:
                        continue
                    if content.model_turn:
                        for part in content.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                b64 = base64.b64encode(part.inline_data.data).decode("ascii")
                                await websocket.send_json(
                                    {
                                        "type": "audio",
                                        "data": b64,
                                        "mime_type": part.inline_data.mime_type or "audio/pcm;rate=24000",
                                    }
                                )
                    if content.input_transcription and content.input_transcription.text:
                        await websocket.send_json(
                            {"type": "input_transcript", "text": content.input_transcription.text}
                        )
                    if content.output_transcription and content.output_transcription.text:
                        await websocket.send_json(
                            {"type": "output_transcript", "text": content.output_transcription.text}
                        )
                    if content.interrupted is True:
                        await websocket.send_json({"type": "interrupted"})

            await asyncio.gather(client_to_gemini(), gemini_to_client())
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "detail": type(exc).__name__})
            await websocket.close(code=1011)
        except Exception:
            return
