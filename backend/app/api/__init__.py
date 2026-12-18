"""FastAPI routers package for REALITYCHECK AI."""

from app.api.analysis_router import router as analysis_router
from app.api.auth_router import router as auth_router

__all__ = ["auth_router", "analysis_router"]
