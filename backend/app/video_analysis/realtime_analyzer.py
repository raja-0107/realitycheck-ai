"""Phase 7: Real-Time Video Frame Analysis reusing the Phase 5 image pipeline."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import cv2
import numpy as np

from app.image_analysis.preprocessing import load_rgb_image_from_bytes
from app.services.image_pipeline import analyze_rgb_frame
from app.services.model_registry import ModelRegistry, get_model_registry
from app.utils.file_validation import validate_image_bytes

logger = logging.getLogger(__name__)


class CameraUnavailableError(RuntimeError):
    """Raised when a local camera device cannot be opened or produces no frame."""


@dataclass(frozen=True)
class RealtimeConfig:
    """Configuration controlling sampling rate and safe frame resizing."""

    sample_interval_ms: int = 1000
    max_frame_dimension: int = 640
    include_jpeg_analysis: bool = False


def resize_frame_if_needed(rgb_frame: np.ndarray, max_dimension: int = 640) -> np.ndarray:
    """Downscale oversized live frames preserving aspect ratio to protect CPU/RAM."""
    if max_dimension < 64:
        raise ValueError("max_dimension must be at least 64 pixels.")
    h, w = rgb_frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dimension:
        return rgb_frame
    scale = max_dimension / float(largest)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def analyze_live_frame_bytes(
    frame_bytes: bytes,
    filename: str = "live_frame.jpg",
    registry: Optional[ModelRegistry] = None,
    config: Optional[RealtimeConfig] = None,
    frame_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate, optionally downscale, and analyze a single sampled live frame via Phase 5."""
    cfg = config or RealtimeConfig()
    validate_image_bytes(frame_bytes, filename)
    rgb_frame = load_rgb_image_from_bytes(frame_bytes)
    original_h, original_w = rgb_frame.shape[:2]
    resized_rgb = resize_frame_if_needed(rgb_frame, max_dimension=cfg.max_frame_dimension)
    proc_h, proc_w = resized_rgb.shape[:2]

    resolved_registry = registry or get_model_registry()
    resolved_id = frame_id or f"live_{uuid.uuid4().hex[:12]}"

    t0 = time.perf_counter()
    phase5_result = analyze_rgb_frame(
        rgb_image=resized_rgb,
        registry=resolved_registry,
        artifact_dir=None,
        frame_id=resolved_id,
        include_jpeg_analysis=cfg.include_jpeg_analysis,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "frame_id": resolved_id,
        "status": "completed",
        "original_resolution": f"{original_w}x{original_h}",
        "processed_resolution": f"{proc_w}x{proc_h}",
        "processing_time_ms": elapsed_ms,
        "ai_detection": phase5_result["ai_detection"],
        "manipulation_detection": phase5_result["manipulation_detection"],
        "forensic_analysis": phase5_result["forensic_analysis"],
        "overall_assessment": phase5_result["overall_assessment"],
        "limitations": [
            *phase5_result["limitations"],
            "Real-time throughput depends on CPU/GPU hardware, frame resolution, and sampling interval.",
        ],
    }


@dataclass
class RealtimeAnalysisSession:
    """Tracks live camera frame sampling, throttling, and measured performance telemetry."""

    config: RealtimeConfig = field(default_factory=RealtimeConfig)
    registry: Optional[ModelRegistry] = None
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: float = field(default_factory=time.perf_counter)
    frames_captured: int = 0
    frames_analyzed: int = 0
    frames_skipped: int = 0
    frames_failed: int = 0
    total_processing_ms: float = 0.0
    last_processing_ms: Optional[float] = None
    last_sample_timestamp: float = 0.0
    last_result: Optional[Dict[str, Any]] = None

    def should_process_now(self, now: Optional[float] = None) -> bool:
        """Return True if the configured sampling interval has elapsed since last analysis."""
        current = now if now is not None else time.perf_counter()
        if self.last_sample_timestamp == 0.0:
            return True
        elapsed_ms = (current - self.last_sample_timestamp) * 1000.0
        return elapsed_ms >= float(self.config.sample_interval_ms)

    def submit_rgb_frame(
        self,
        rgb_frame: np.ndarray,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Accept a captured live frame, enforcing configurable sampling and measuring latency."""
        current = now if now is not None else time.perf_counter()
        self.frames_captured += 1

        if not self.should_process_now(current):
            self.frames_skipped += 1
            return {
                "status": "skipped_sampling",
                "session_id": self.session_id,
                "performance": self.performance_metrics(current),
                "latest_result": self.last_result,
            }

        self.last_sample_timestamp = current
        t0 = time.perf_counter()
        try:
            resized = resize_frame_if_needed(
                rgb_frame, max_dimension=self.config.max_frame_dimension
            )
            resolved_registry = self.registry or get_model_registry()
            res = analyze_rgb_frame(
                rgb_image=resized,
                registry=resolved_registry,
                artifact_dir=None,
                frame_id=f"{self.session_id}_f{self.frames_analyzed + 1:05d}",
                include_jpeg_analysis=self.config.include_jpeg_analysis,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.frames_analyzed += 1
            self.total_processing_ms += elapsed_ms
            self.last_processing_ms = round(elapsed_ms, 2)
            self.last_result = res
            return {
                "status": "analyzed",
                "session_id": self.session_id,
                "performance": self.performance_metrics(),
                "latest_result": res,
            }
        except Exception as exc:
            logger.exception("Real-time frame analysis error")
            self.frames_failed += 1
            return {
                "status": "failed",
                "session_id": self.session_id,
                "error": f"Live frame processing failed ({type(exc).__name__}).",
                "performance": self.performance_metrics(),
                "latest_result": self.last_result,
            }

    def performance_metrics(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Return actual measured capture and inference metrics (never fabricated)."""
        current = now if now is not None else time.perf_counter()
        elapsed_sec = max(1e-6, current - self.started_at)
        avg_ms = (
            round(self.total_processing_ms / self.frames_analyzed, 2)
            if self.frames_analyzed > 0
            else None
        )
        analysis_hz = round(self.frames_analyzed / elapsed_sec, 3)
        return {
            "session_id": self.session_id,
            "frames_captured": self.frames_captured,
            "frames_analyzed": self.frames_analyzed,
            "frames_skipped": self.frames_skipped,
            "frames_failed": self.frames_failed,
            "last_processing_ms": self.last_processing_ms,
            "average_processing_ms": avg_ms,
            "analysis_frequency_hz": analysis_hz,
            "configured_sample_interval_ms": self.config.sample_interval_ms,
        }


def capture_single_camera_frame(camera_index: int = 0) -> np.ndarray:
    """Capture a single RGB frame from a local OpenCV camera device if available."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise CameraUnavailableError(
            f"Camera device {camera_index} is unavailable or permission was denied."
        )
    try:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise CameraUnavailableError(
                f"Camera device {camera_index} opened but failed to return a frame."
            )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
