"""FastAPI application entrypoint for the NammaTicket backend and Daylight UI.

Feature & Use Cases:
- Builds the FastAPI application (`create_app()`) with system health routes,
  minimal Gemini text test route, and NammaTicket BMTC 500D ticketing routes.
- Serves the BMTC Daylight conductor web app at `GET /app`.
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes.agent import router as agent_router
from app.api.routes.audit import router as audit_router
from app.api.routes.gemini import router as gemini_router
from app.api.routes.health import router as health_router
from app.api.routes.passes import router as passes_router
from app.api.routes.tickets import router as tickets_router
from app.api.routes.voice import router as voice_router
from app.core.config import get_settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Voice-first AI ticketing copilot for public transport conductors.",
    )
    application.include_router(health_router)
    application.include_router(gemini_router)
    application.include_router(tickets_router)
    application.include_router(voice_router)
    application.include_router(passes_router)
    application.include_router(agent_router)
    application.include_router(audit_router)

    @application.get("/app", include_in_schema=False)
    def serve_conductor_ui() -> FileResponse:
        """Serve the BMTC Daylight NammaTicket conductor mobile web interface."""
        return FileResponse(STATIC_DIR / "index.html")

    return application


app = create_app()
