"""FastAPI application entrypoint and factory for REALITYCHECK AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analysis_router import router as analysis_router
from app.api.attribution_router import router as attribution_router
from app.api.lab_router import router as lab_router
from app.core.config import settings
from app.database.db import init_db
from app.database.repository import (
    ensure_default_workspace_user,
    fail_stale_inflight_jobs,
)
from app.services.job_manager import VideoJobManager
from app.services.model_registry import ModelRegistry, get_model_registry


def create_app(
    db_path: Optional[Path] = None,
    registry: Optional[ModelRegistry] = None,
    reports_dir: Optional[Path] = None,
    artifacts_dir: Optional[Path] = None,
    temp_dir: Optional[Path] = None,
    gemini_client_factory: Optional[Callable[[str, int], Any]] = None,
) -> FastAPI:
    """Create and configure a REALITYCHECK AI FastAPI instance with isolated state."""
    resolved_db = (db_path or settings.database_path).resolve()
    resolved_registry = registry or get_model_registry()
    resolved_reports = (reports_dir or settings.reports_dir).resolve()
    resolved_artifacts = (artifacts_dir or settings.artifacts_dir).resolve()
    resolved_temp = (temp_dir or settings.temp_dir).resolve()

    init_db(resolved_db)
    ensure_default_workspace_user(resolved_db)
    fail_stale_inflight_jobs(resolved_db)
    resolved_reports.mkdir(parents=True, exist_ok=True)
    resolved_artifacts.mkdir(parents=True, exist_ok=True)
    resolved_temp.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if resolved_registry.efficientnet.status == "uninitialized":
            resolved_registry.load_all()
        yield

    application = FastAPI(
        title=settings.project_name,
        description="AI-Powered Image, Video, and Audio Authenticity Detection System",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.state.db_path = resolved_db
    application.state.registry = resolved_registry
    application.state.reports_dir = resolved_reports
    application.state.artifacts_dir = resolved_artifacts
    application.state.temp_dir = resolved_temp
    application.state.job_manager = VideoJobManager()
    application.state.gemini_client_factory = gemini_client_factory

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    application.include_router(analysis_router)
    application.include_router(attribution_router)
    application.include_router(lab_router)
    return application


app = create_app()
