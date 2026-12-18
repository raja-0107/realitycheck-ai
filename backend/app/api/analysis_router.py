"""Protected media analysis, dashboard metrics, Gemini explanation, history, reports, and artifact endpoints."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.audio_analysis.audio_pipeline import analyze_audio_file
from app.audio_analysis.metadata import AudioValidationError
from app.auth.dependencies import AuthenticatedUser, get_current_user
from app.core.config import get_gemini_api_key, get_groq_api_key, settings
from app.database.db import init_db
from app.database.repository import (
    delete_analysis,
    get_analysis_record,
    get_job,
    get_user_dashboard_summary,
    list_history,
    mark_report_generated,
    save_analysis,
    update_analysis_result,
)
from app.reports.pdf_generator import PDFGenerationError, generate_investigation_pdf
from app.services.gemini_explainer import explain_analysis_with_gemini
from app.services.groq_explainer import explain_analysis_with_groq
from app.services.image_pipeline import analyze_image_bytes
from app.services.job_manager import VideoJobManager
from app.services.model_registry import ModelRegistry, get_model_registry
from app.utils.file_validation import (
    FileValidationError,
    generate_safe_internal_filename,
    sanitize_filename,
    validate_safe_subpath,
)
from app.video_analysis.metadata import VideoValidationError, validate_video_file
from app.video_analysis.realtime_analyzer import analyze_live_frame_bytes

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Forensic Analysis"])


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


def _get_job_manager(request: Request) -> VideoJobManager:
    mgr = getattr(request.app.state, "job_manager", None)
    if mgr is None:
        mgr = VideoJobManager()
        request.app.state.job_manager = mgr
    return mgr


def _get_gemini_factory(request: Request) -> Optional[Callable[[str, int], Any]]:
    return getattr(request.app.state, "gemini_client_factory", None)


def _resolve_gemini_context(
    result: Dict[str, Any],
    artifact_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Return existing completed Gemini explanation or generate one if GEMINI_API_KEY is configured."""
    existing = result.get("gemini_investigation_explanation")
    if isinstance(existing, dict) and existing.get("status") == "completed":
        return existing

    prior_gemini = result.get("gemini_explanation")
    if (
        isinstance(prior_gemini, dict)
        and prior_gemini.get("status") == "completed"
        and prior_gemini.get("provider") != "groq"
    ):
        result["gemini_investigation_explanation"] = prior_gemini
        return prior_gemini

    if get_gemini_api_key():
        try:
            gem = explain_analysis_with_gemini(result, artifact_dir=artifact_dir)
            if gem.get("status") == "completed":
                result["gemini_investigation_explanation"] = gem
                return gem
        except Exception:
            logger.debug("Optional Gemini pre-context skipped due to error.")
    return None


async def _read_upload_limited(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    """Read upload stream safely bounded to max_bytes."""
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
    """Stream an upload safely to a temporary file inside temp_dir with extension and size limits."""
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


@router.get("/health")
def health_check(request: Request) -> Dict[str, Any]:
    """Return service readiness, FFmpeg presence, database availability, Gemini key config status, and model statuses."""
    db_path = _get_db_path(request)
    db_ready = False
    try:
        init_db(db_path)
        db_ready = True
    except Exception:
        db_ready = False

    registry = _get_registry(request)
    groq_ready = bool(get_groq_api_key())
    gemini_ready = bool(get_gemini_api_key())
    return {
        "status": "ok" if db_ready else "degraded",
        "project_name": settings.project_name,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "database_ready": db_ready,
        "groq_configured": groq_ready,
        "gemini_configured": gemini_ready or groq_ready,
        "models": registry.health_status(),
    }


@router.get("/dashboard/summary")
def get_dashboard_summary(
    request: Request,
    days: int = Query(default=30, ge=1, le=365),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return real per-user dashboard statistics and daily trend data computed strictly from SQLite."""
    db_path = _get_db_path(request)
    return get_user_dashboard_summary(
        user_id=current_user.id,
        days=days,
        db_path=db_path,
    )


@router.post("/analyze/image")
async def analyze_image_endpoint(
    request: Request,
    file: UploadFile = File(...),
    include_gemini: bool = Form(default=False),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Validate and analyze an uploaded image, persist user-owned results, and return structured JSON."""
    raw_bytes = await _read_upload_limited(file, settings.max_image_size_bytes, "Image")
    analysis_id = uuid.uuid4().hex
    artifacts_dir = _get_artifacts_dir(request)
    artifact_dir = validate_safe_subpath(artifacts_dir, artifacts_dir / current_user.id / analysis_id)
    registry = _get_registry(request)
    db_path = _get_db_path(request)

    try:
        result = analyze_image_bytes(
            image_bytes=raw_bytes,
            filename=file.filename or "upload.jpg",
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=analysis_id,
            include_gemini=False,
        )
    except FileValidationError as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        logger.exception("Image analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image analysis failed ({type(exc).__name__}).",
        ) from exc

    if include_gemini:
        gemini_ctx = _resolve_gemini_context(result, artifact_dir=artifact_dir)
        groq_out = explain_analysis_with_groq(
            result,
            client_factory=_get_gemini_factory(request),
            artifact_dir=artifact_dir,
            gemini_explanation=gemini_ctx,
        )
        result["groq_explanation"] = groq_out
        result["gemini_explanation"] = groq_out

    save_analysis(
        user_id=current_user.id,
        result=result,
        artifact_dir=artifact_dir,
        db_path=db_path,
    )
    return result


@router.post("/analyze/audio")
async def analyze_audio_endpoint(
    request: Request,
    file: UploadFile = File(...),
    segment_seconds: Optional[float] = Form(default=None),
    include_gemini: bool = Form(default=False),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Validate and analyze an uploaded audio file (MP3/WAV/M4A/FLAC/OGG) with DSP visuals & detection."""
    temp_dir = _get_temp_dir(request)
    tmp_path = await _save_upload_temp_file(
        upload=file,
        temp_dir=temp_dir,
        allowed_extensions=settings.allowed_audio_extensions,
        max_bytes=settings.max_audio_size_bytes,
        label="Audio",
    )

    analysis_id = uuid.uuid4().hex
    artifacts_dir = _get_artifacts_dir(request)
    artifact_dir = validate_safe_subpath(artifacts_dir, artifacts_dir / current_user.id / analysis_id)
    registry = _get_registry(request)
    db_path = _get_db_path(request)

    try:
        result = analyze_audio_file(
            audio_path=tmp_path,
            original_filename=file.filename or "upload.wav",
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=analysis_id,
            segment_seconds=segment_seconds,
            include_gemini=False,
        )
    except AudioValidationError as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(artifact_dir, ignore_errors=True)
        logger.exception("Audio analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio analysis failed ({type(exc).__name__}).",
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    if include_gemini:
        gemini_ctx = _resolve_gemini_context(result)
        groq_out = explain_analysis_with_groq(
            result,
            client_factory=_get_gemini_factory(request),
            gemini_explanation=gemini_ctx,
        )
        result["groq_explanation"] = groq_out
        result["gemini_explanation"] = groq_out

    save_analysis(
        user_id=current_user.id,
        result=result,
        artifact_dir=artifact_dir,
        db_path=db_path,
    )
    return result


@router.post("/analyze/video")
async def analyze_video_endpoint(
    request: Request,
    file: UploadFile = File(...),
    sample_interval_seconds: float = Form(default=1.0),
    include_gemini: bool = Form(default=False),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Validate uploaded video and launch concurrency-bounded background frame analysis job."""
    if sample_interval_seconds <= 0.1 or sample_interval_seconds > 60.0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sample_interval_seconds must be between 0.1 and 60.0 seconds.",
        )

    temp_dir = _get_temp_dir(request)
    tmp_path = await _save_upload_temp_file(
        upload=file,
        temp_dir=temp_dir,
        allowed_extensions=settings.allowed_video_extensions,
        max_bytes=settings.max_video_size_bytes,
        label="Video",
    )

    try:
        meta = validate_video_file(tmp_path, original_filename=file.filename)
    except VideoValidationError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    estimated_sampled = max(1, min(120, int(meta.duration_seconds / max(0.25, sample_interval_seconds)) + 1))

    job_mgr = _get_job_manager(request)
    return job_mgr.submit_video_job(
        video_path=tmp_path,
        original_filename=meta.filename,
        user_id=current_user.id,
        registry=_get_registry(request),
        artifact_dir=_get_artifacts_dir(request),
        sample_interval_seconds=float(sample_interval_seconds),
        include_gemini=include_gemini,
        db_path=_get_db_path(request),
        gemini_client_factory=_get_gemini_factory(request),
        estimated_total_frames=estimated_sampled,
    )


@router.post("/analyze/frame")
async def analyze_live_frame_endpoint(
    request: Request,
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Analyze a single sampled camera/live video frame synchronously without bloating history."""
    _ = current_user
    raw_bytes = await _read_upload_limited(file, settings.max_image_size_bytes, "Frame image")
    registry = _get_registry(request)
    try:
        return analyze_live_frame_bytes(
            frame_bytes=raw_bytes,
            filename=file.filename or "live_frame.jpg",
            registry=registry,
        )
    except FileValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/jobs/{job_id}")
def get_job_status(
    job_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Poll background video job status and completed results (strictly user-scoped)."""
    db_path = _get_db_path(request)
    job = get_job(job_id=job_id, user_id=current_user.id, db_path=db_path)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


@router.get("/results/{analysis_id}")
def get_analysis_result(
    analysis_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Retrieve a stored image, video, or audio investigation JSON strictly owned by caller."""
    db_path = _get_db_path(request)
    record = get_analysis_record(
        analysis_id=analysis_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")
    result = dict(record["result"])
    result["report_available"] = record["report_available"]
    return result


@router.post("/results/{analysis_id}/explain")
def explain_existing_result(
    analysis_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Run Gemini explanation on verified technical outputs of a user-owned analysis and persist it."""
    db_path = _get_db_path(request)
    record = get_analysis_record(
        analysis_id=analysis_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    result = dict(record["result"])
    art_dir = Path(record["artifact_dir"]) if record.get("artifact_dir") else None
    gemini_ctx = _resolve_gemini_context(result, artifact_dir=art_dir)
    explanation = explain_analysis_with_groq(
        result,
        client_factory=_get_gemini_factory(request),
        artifact_dir=art_dir,
        gemini_explanation=gemini_ctx,
    )
    result["groq_explanation"] = explanation
    result["gemini_explanation"] = explanation
    update_analysis_result(
        analysis_id=analysis_id,
        user_id=current_user.id,
        result=result,
        db_path=db_path,
    )
    return {
        "analysis_id": analysis_id,
        "gemini_explanation": explanation,
        "groq_explanation": explanation,
        "result": result,
    }


@router.post("/reports/{analysis_id}")
def generate_report_endpoint(
    analysis_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Generate and persist a downloadable PDF investigation report for a user-owned analysis."""
    db_path = _get_db_path(request)
    record = get_analysis_record(
        analysis_id=analysis_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    reports_dir = _get_reports_dir(request)
    user_reports_dir = validate_safe_subpath(reports_dir, reports_dir / current_user.id)
    user_reports_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = validate_safe_subpath(user_reports_dir, user_reports_dir / f"{analysis_id}.pdf")
    art_dir = Path(record["artifact_dir"]) if record.get("artifact_dir") else None

    try:
        generate_investigation_pdf(
            analysis_result=record["result"],
            output_pdf_path=pdf_path,
            artifact_dir=art_dir,
        )
    except PDFGenerationError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    mark_report_generated(
        analysis_id=analysis_id,
        user_id=current_user.id,
        report_path=pdf_path,
        db_path=db_path,
    )
    return {
        "analysis_id": analysis_id,
        "status": "completed",
        "download_url": f"/api/reports/{analysis_id}/download",
    }


@router.get("/reports/{analysis_id}/download")
def download_report_endpoint(
    analysis_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> FileResponse:
    """Download an existing user-owned PDF investigation report."""
    db_path = _get_db_path(request)
    record = get_analysis_record(
        analysis_id=analysis_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None or not record.get("report_available") or not record.get("report_path"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation report not found.")

    reports_dir = _get_reports_dir(request)
    user_reports_dir = validate_safe_subpath(reports_dir, reports_dir / current_user.id)
    try:
        resolved_pdf = validate_safe_subpath(user_reports_dir, Path(record["report_path"]))
    except FileValidationError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    if not resolved_pdf.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report file is missing on disk.")

    return FileResponse(
        path=str(resolved_pdf),
        media_type="application/pdf",
        filename=f"realitycheck_report_{analysis_id}.pdf",
    )


@router.get("/history")
def list_user_history(
    request: Request,
    media_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Return chronological investigation history scoped strictly to the authenticated user."""
    db_path = _get_db_path(request)
    return list_history(
        user_id=current_user.id,
        media_type=media_type,
        search=search,
        db_path=db_path,
    )


@router.delete("/history/{analysis_id}")
def delete_user_history_item(
    analysis_id: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Delete a user-owned investigation record and safely clean up its disk artifacts and PDF report."""
    db_path = _get_db_path(request)
    deleted_record = delete_analysis(
        analysis_id=analysis_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if deleted_record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")

    artifacts_dir = _get_artifacts_dir(request)
    user_art_root = validate_safe_subpath(artifacts_dir, artifacts_dir / current_user.id)
    if deleted_record.get("artifact_dir"):
        try:
            safe_art = validate_safe_subpath(user_art_root, Path(deleted_record["artifact_dir"]))
            if safe_art != user_art_root:
                shutil.rmtree(safe_art, ignore_errors=True)
        except FileValidationError:
            pass

    reports_dir = _get_reports_dir(request)
    user_rep_root = validate_safe_subpath(reports_dir, reports_dir / current_user.id)
    if deleted_record.get("report_path"):
        try:
            safe_rep = validate_safe_subpath(user_rep_root, Path(deleted_record["report_path"]))
            safe_rep.unlink(missing_ok=True)
        except FileValidationError:
            pass

    return {"deleted": True, "analysis_id": analysis_id}


@router.get("/artifacts/{analysis_id}/{artifact_path:path}")
def serve_user_artifact(
    analysis_id: str,
    artifact_path: str,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> FileResponse:
    """Serve generated visual evidence artifacts strictly confined inside the user's analysis folder."""
    if not artifact_path or ".." in Path(artifact_path).parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact path.",
        )

    db_path = _get_db_path(request)
    record = get_analysis_record(
        analysis_id=analysis_id,
        user_id=current_user.id,
        db_path=db_path,
    )
    if record is None or not record.get("artifact_dir"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found.")

    base_dir = Path(record["artifact_dir"])
    try:
        resolved_file = validate_safe_subpath(base_dir, base_dir / artifact_path)
    except FileValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not resolved_file.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found.")

    return FileResponse(path=str(resolved_file))
