"""Concurrency-limited background job manager for asynchronous video analysis."""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from app.core.config import settings
from app.database.repository import create_job, save_analysis, update_job
from app.services.groq_explainer import explain_analysis_with_groq
from app.services.model_registry import ModelRegistry
from app.video_analysis.metadata import VideoValidationError
from app.video_analysis.video_pipeline import analyze_video_file

logger = logging.getLogger(__name__)


class VideoJobManager:
    """Runs asynchronous video investigations with bounded concurrency."""

    def __init__(self, max_concurrent: Optional[int] = None) -> None:
        limit = max(1, int(max_concurrent or settings.max_concurrent_video_jobs))
        self._semaphore = threading.Semaphore(limit)
        self._threads: Dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    def submit_video_job(
        self,
        video_path: Path,
        original_filename: str,
        user_id: str,
        registry: ModelRegistry,
        artifact_dir: Path,
        sample_interval_seconds: float = 1.0,
        max_frames: int = 120,
        include_gemini: bool = False,
        db_path: Optional[Path] = None,
        gemini_client_factory: Optional[Callable[[str, int], Any]] = None,
        estimated_total_frames: int = 0,
    ) -> Dict[str, Any]:
        """Persist a queued job record and dispatch background analysis thread."""
        analysis_id = uuid.uuid4().hex
        job_id = f"job_{uuid.uuid4().hex[:16]}"
        job_record = create_job(
            job_id=job_id,
            analysis_id=analysis_id,
            user_id=user_id,
            total_frames=estimated_total_frames,
            db_path=db_path,
        )

        worker = threading.Thread(
            target=self._run_worker,
            kwargs={
                "job_id": job_id,
                "analysis_id": analysis_id,
                "user_id": user_id,
                "video_path": video_path,
                "original_filename": original_filename,
                "registry": registry,
                "artifact_dir": artifact_dir / user_id / analysis_id,
                "sample_interval_seconds": sample_interval_seconds,
                "max_frames": max_frames,
                "include_gemini": include_gemini,
                "db_path": db_path,
                "gemini_client_factory": gemini_client_factory,
                "estimated_total_frames": estimated_total_frames,
            },
            daemon=True,
            name=f"rc-video-{job_id}",
        )
        with self._lock:
            self._threads[job_id] = worker
        worker.start()
        return job_record

    def _run_worker(
        self,
        job_id: str,
        analysis_id: str,
        user_id: str,
        video_path: Path,
        original_filename: str,
        registry: ModelRegistry,
        artifact_dir: Path,
        sample_interval_seconds: float,
        max_frames: int,
        include_gemini: bool,
        db_path: Optional[Path],
        gemini_client_factory: Optional[Callable[[str, int], Any]],
        estimated_total_frames: int,
    ) -> None:
        try:
            with self._semaphore:
                update_job(
                    job_id=job_id,
                    user_id=user_id,
                    status="processing",
                    progress_percent=5,
                    frames_processed=0,
                    total_frames=estimated_total_frames,
                    error=None,
                    db_path=db_path,
                )

                def _on_progress(done: int, total: int) -> None:
                    pct = 10 + int((done / max(1, total)) * 85)
                    update_job(
                        job_id=job_id,
                        user_id=user_id,
                        status="processing",
                        progress_percent=min(95, pct),
                        frames_processed=done,
                        total_frames=total,
                        error=None,
                        db_path=db_path,
                    )

                result = analyze_video_file(
                    video_path=video_path,
                    original_filename=original_filename,
                    sample_interval_seconds=sample_interval_seconds,
                    max_frames=max_frames,
                    registry=registry,
                    artifact_dir=artifact_dir,
                    analysis_id=analysis_id,
                    progress_callback=_on_progress,
                    include_gemini=False,
                )

                if include_gemini:
                    groq_out = explain_analysis_with_groq(
                        result,
                        client_factory=gemini_client_factory,
                        artifact_dir=artifact_dir,
                    )
                    result["groq_explanation"] = groq_out
                    result["gemini_explanation"] = groq_out

                save_analysis(
                    user_id=user_id,
                    result=result,
                    artifact_dir=artifact_dir,
                    db_path=db_path,
                )

                summary = result.get("analysis_summary") or {}
                total_done = int(summary.get("frames_extracted") or estimated_total_frames or 1)
                update_job(
                    job_id=job_id,
                    user_id=user_id,
                    status="completed",
                    progress_percent=100,
                    frames_processed=total_done,
                    total_frames=total_done,
                    error=None,
                    db_path=db_path,
                )
        except VideoValidationError as exc:
            logger.warning("Video job %s validation failed: %s", job_id, exc)
            shutil.rmtree(artifact_dir, ignore_errors=True)
            update_job(
                job_id=job_id,
                user_id=user_id,
                status="failed",
                progress_percent=100,
                frames_processed=0,
                total_frames=estimated_total_frames,
                error=str(exc),
                db_path=db_path,
            )
        except Exception as exc:
            logger.exception("Video job %s failed unexpectedly", job_id)
            shutil.rmtree(artifact_dir, ignore_errors=True)
            update_job(
                job_id=job_id,
                user_id=user_id,
                status="failed",
                progress_percent=100,
                frames_processed=0,
                total_frames=estimated_total_frames,
                error=f"Video processing failed ({type(exc).__name__}).",
                db_path=db_path,
            )
        finally:
            try:
                video_path.unlink(missing_ok=True)
            except Exception:
                pass
            with self._lock:
                self._threads.pop(job_id, None)
