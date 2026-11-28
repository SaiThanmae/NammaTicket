"""System root, browser UI entrypoint, and health-check endpoints."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from app.core.config import get_settings

router = APIRouter(tags=["System"])
STATIC_INDEX = Path(__file__).resolve().parents[2] / "static" / "index.html"


@router.get("/", response_model=None)
def read_root(request: Request) -> dict[str, str] | FileResponse:
    """Serve the NammaTicket UI to browsers and JSON service metadata to API clients."""
    accept = request.headers.get("accept", "").lower()
    if "text/html" in accept and STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX)

    settings = get_settings()
    return {
        "service": settings.app_name,
        "status": "running",
        "environment": settings.app_env,
        "version": settings.app_version,
    }


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status for monitoring and readiness checks."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
    }
