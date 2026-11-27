"""System root and health-check endpoints."""

from fastapi import APIRouter

from app.core.config import get_settings

router = APIRouter(tags=["System"])


@router.get("/")
def read_root() -> dict[str, str]:
    """Return basic service metadata for NammaTicket."""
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
