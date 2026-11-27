"""Tool-calling Conductor Agent API endpoint.

Feature & Use Cases:
- `POST /api/agent/assist`: Invokes the Gemini 4 Neon native tool-calling loop
  for multi-stop split group fares, voice stage advancement, live cash pouch
  queries, and Bengaluru BMTC passenger transfer guidance.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.core.genai_clients import GeminiConfigError
from app.services.conductor_agent_service import (
    ConductorAgentResponse,
    run_conductor_agent,
)

router = APIRouter(prefix="/api/agent", tags=["Conductor AI Agent"])


class AgentAssistRequest(BaseModel):
    """Natural-language operational request for the Conductor Agent."""

    query: str = Field(..., min_length=1, max_length=500)
    boarding_stage_id: str = Field(default="agara_junction")
    speak_reply: bool = Field(default=True)


@router.post("/assist", response_model=ConductorAgentResponse)
async def conductor_agent_assist(payload: AgentAssistRequest) -> ConductorAgentResponse:
    """Run Gemini 4 Neon with native tools and return reply + live tool trace."""
    cleaned = payload.query.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query must not be empty.",
        )
    try:
        return await run_conductor_agent(
            query=cleaned,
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
            detail=f"Conductor Agent error: {type(exc).__name__}",
        ) from exc
