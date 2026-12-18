"""Phase 9: FastAPI endpoints for Media Origin & Tool Attribution Intelligence."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse

from app.attribution.attribution_explainer import attach_attribution_groq_explanation
from app.attribution.attribution_report import (
    AttributionReportError,
    generate_attribution_pdf,
)
from app.attribution.audio_attribution import (
    AudioAttributionValidationError,
    analyze_audio_attribution,
)
from app.attribution.image_attribution import analyze_image_attribution
from app.attribution.video_attribution import (
    VideoAttributionValidationError,
    analyze_video_attribution,
)
from app.auth.dependencies import AuthenticatedUser, get_current_user
from app.core.config import settings
from app.database.repository import (
    get_attribution_investigation,
    list_attribution_history,
    mark_attribution_report_generated,
    save_attribution_investigation,
    update_attribution_investigation_result,
)
from app.services.model_registry import ModelRegistry, get_model_registry
from app.utils.file_validation import (
    FileValidationError,
    generate_safe_internal_filename,
    sanitize_filename,
    validate_safe_subpath,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/attribution", tags=["Media Origin & Tool Attribution"])


def _get_db_path(request: Request) -> Path:
    return getattr(request.app.state, "db_path", None) or settings.database_path


def _get_registry(request: Request) -> ModelRegistry:
    return getattr(request.app.state, "registry", None) or get_model_registry()


def _get_artifacts_dir(request: Request) -> Path:
    return getattr(request.app.state, "artifacts_dir", None) or settings.artifacts_dir


def _get_reports_dir(request: Request) -> Path:
    return getattr(request.app.state, "reports_dir", None) or settings.reports_dir


def _get_temp_dir(request: Request) -> Path:
    return getattr(request.app.state, "temp_dir", None) or settings.temp_dir


def _get_groq_factory(request: Request) -> Optional[Callable[[str, int], Any]]:
    return getattr(request.app.state, "groq_client_factory", None) or getattr(
        request.app.state, "gemini_client_factory", None
    )


async def _read_upload_limited(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{label} exceeds maximum allowed size of {max_mb:.1f} MB.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {label.lower()} file is empty.",
        )
    return data


async def _save_upload_temp_file(
    upload: UploadFile,
    temp_dir: Path,
    allowed_extensions: tuple[str, ...],
    max_bytes: int,
    label: str,
) -> Path:
    safe_name = sanitize_filename(upload.filename, fallback=f"upload{allowed_extensions[0]}")
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {label.lower()} format '{ext or 'none'}'. Allowed: {', '.join(allowed_extensions)}.",
        )

    temp_dir.mkdir(parents=True, exist_ok=True)
    internal_name = generate_safe_internal_filename(ext)
    dest = validate_safe_subpath(temp_dir, temp_dir / internal_name)

    total = 0
    try:
        with dest.open("wb") as fp:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    max_mb = max_bytes / (1024 * 1024)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"{label} exceeds maximum allowed size of {max_mb:.1f} MB.",
                    )
                fp.write(chunk)
        if total == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded {label.lower()} file is empty.",
            )
        return dest
    except Exception:
        dest.unlink(missing_ok=True)
        raise


@router.post("/image")
async def attribute_image_endpoint(
    request: Request,
    file: UploadFile = File(...),
    include_groq: Optional[bool] = Form(default=None),
    include_gemini: bool = Form(default=True),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Run Media Origin & Tool Attribution on an uploaded image and persist results to SQLite."""
    safe_name = sanitize_filename(file.filename, fallback="upload.jpg")
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in settings.allowed_image_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format '{ext}'. Allowed: {', '.join(settings.allowed_image_extensions)}.",
        )

    raw_bytes = await _read_upload_limited(file, settings.max_image_size_bytes, "Image")
    investigation_id = uuid.uuid4().hex
    artifacts_dir = _get_artifacts_dir(request)
    artifact_dir = validate_safe_subpath(
        artifacts_dir, artifacts_dir / current_user.id / f"attr_{investigation_id}"
    )

    try:
        result = analyze_image_attribution(
            image_bytes=raw_bytes,
            filename=safe_name,
            registry=_get_registry(request),
            artifact_dir=artifact_dir,
            analysis_id=investigation_id,
            include_groq=include_groq if include_groq is not None else include_gemini,
            groq_client_factory=_get_groq_factory(request),
        )
    except FileValidationError as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        logger.exception("Image attribution failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image attribution failed ({type(exc).__name__}).",
        ) from exc

    saved = save_attribution_investigation(
        user_id=current_user.id,
        result=result,
        artifact_dir=artifact_dir,
        db_path=_get_db_path(request),
    )
    return saved


@router.post("/video")
async def attribute_video_endpoint(
    request: Request,
    file: UploadFile = File(...),
    sample_interval_seconds: float = Form(default=1.0),
    include_groq: Optional[bool] = Form(default=None),
    include_gemini: bool = Form(default=True),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Run Media Origin & Tool Attribution on an uploaded video (MP4/AVI/MOV/MKV/WEBM)."""
    if sample_interval_seconds <= 0.1 or sample_interval_seconds > 60.0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sample_interval_seconds must be between 0.1 and 60.0 seconds.",
        )

    tmp_path = await _save_upload_temp_file(
        upload=file,
        temp_dir=_get_temp_dir(request),
        allowed_extensions=settings.allowed_attribution_video_extensions,
        max_bytes=settings.max_video_size_bytes,
        label="Video",
    )

    investigation_id = uuid.uuid4().hex
    artifacts_dir = _get_artifacts_dir(request)
    artifact_dir = validate_safe_subpath(
        artifacts_dir, artifacts_dir / current_user.id / f"attr_{investigation_id}"
    )

    try:
        result = analyze_video_attribution(
            video_path=tmp_path,
            original_filename=file.filename or "upload.mp4",
            registry=_get_registry(request),
            artifact_dir=artifact_dir,
            analysis_id=investigation_id,
            sample_interval_seconds=float(sample_interval_seconds),
            include_groq=include_groq if include_groq is not None else include_gemini,
            groq_client_factory=_get_groq_factory(request),
        )
    except (VideoAttributionValidationError, FileValidationError) as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        logger.exception("Video attribution failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Video attribution failed ({type(exc).__name__}).",
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    saved = save_attribution_investigation(
        user_id=current_user.id,
        result=result,
        artifact_dir=artifact_dir,
        db_path=_get_db_path(request),
    )
    return saved


@router.post("/audio")
async def attribute_audio_endpoint(
    request: Request,
    file: UploadFile = File(...),
    segment_seconds: Optional[float] = Form(default=None),
    include_groq: Optional[bool] = Form(default=None),
    include_gemini: bool = Form(default=True),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Run Media Origin & Tool Attribution on an uploaded audio file (MP3/WAV/FLAC/M4A/AAC/OGG)."""
    tmp_path = await _save_upload_temp_file(
        upload=file,
        temp_dir=_get_temp_dir(request),
        allowed_extensions=settings.allowed_attribution_audio_extensions,
        max_bytes=settings.max_audio_size_bytes,
        label="Audio",
    )

    investigation_id = uuid.uuid4().hex
    artifacts_dir = _get_artifacts_dir(request)
    artifact_dir = validate_safe_subpath(
        artifacts_dir, artifacts_dir / current_user.id / f"attr_{investigation_id}"
    )

    try:
        result = analyze_audio_attribution(
            audio_path=tmp_path,
            original_filename=file.filename or "upload.wav",
            registry=_get_registry(request),
            artifact_dir=artifact_dir,
            analysis_id=investigation_id,
            segment_seconds=segment_seconds,
            include_groq=include_groq if include_groq is not None else include_gemini,
            groq_client_factory=_get_groq_factory(request),
        )
    except (AudioAttributionValidationError, FileValidationError) as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        logger.exception("Audio attribution failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio attribution failed ({type(exc).__name__}).",
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    saved = save_attribution_investigation(
        user_id=current_user.id,
        result=result,
        artifact_dir=artifact_dir,
        db_path=_get_db_path(request),
    )
    return saved


@router.get("/history")
def list_attribution_history_endpoint(
    request: Request,
    media_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """List past attribution investigations owned by the current workspace/user."""
    return list_attribution_history(
        user_id=current_user.id,
        media_type=media_type,
        search=search,
        db_path=_get_db_path(request),
    )


@router.get("/{investigation_id}")
def get_attribution_investigation_endpoint(
    investigation_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Retrieve full persisted Media Origin & Tool Attribution investigation JSON."""
    record = get_attribution_investigation(
        investigation_id=investigation_id,
        user_id=current_user.id,
        db_path=_get_db_path(request),
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attribution investigation not found.",
        )
    return dict(record["result"])


@router.post("/{investigation_id}/explain")
def explain_attribution_investigation_endpoint(
    investigation_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Generate and persist a plain-English Groq AI explanation for a stored attribution record."""
    db_path = _get_db_path(request)
    record = get_attribution_investigation(
        investigation_id=investigation_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attribution investigation not found.",
        )

    updated = attach_attribution_groq_explanation(
        record["result"],
        client_factory=_get_groq_factory(request),
    )
    update_attribution_investigation_result(
        investigation_id=investigation_id,
        user_id=current_user.id,
        result=updated,
        db_path=db_path,
    )
    return updated


@router.get("/{investigation_id}/report")
def download_attribution_report_endpoint(
    investigation_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> FileResponse:
    """Generate (if needed) and stream a downloadable PDF Attribution Investigation Report."""
    db_path = _get_db_path(request)
    record = get_attribution_investigation(
        investigation_id=investigation_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attribution investigation not found.",
        )

    reports_dir = _get_reports_dir(request)
    user_reports_dir = validate_safe_subpath(reports_dir, reports_dir / current_user.id)
    user_reports_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = validate_safe_subpath(
        user_reports_dir, user_reports_dir / f"attribution_{investigation_id}.pdf"
    )

    try:
        generate_attribution_pdf(
            attribution_result=record["result"],
            output_pdf_path=pdf_path,
        )
    except AttributionReportError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    mark_attribution_report_generated(
        investigation_id=investigation_id,
        user_id=current_user.id,
        report_path=pdf_path,
        db_path=db_path,
    )
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"realitycheck_attribution_{investigation_id}.pdf",
    )
