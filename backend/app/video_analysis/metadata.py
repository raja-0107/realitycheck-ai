"""Phase 6: Video validation and metadata extraction using OpenCV and FFprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from app.core.config import settings
from app.utils.file_validation import sanitize_filename


class VideoValidationError(ValueError):
    """Raised when an uploaded video is unsupported, empty, or corrupted."""


@dataclass(frozen=True)
class VideoMetadata:
    """Validated metadata extracted from a video container."""

    filename: str
    video_format: str
    duration_seconds: float
    fps: float
    width: int
    height: int
    resolution: str
    total_frames: int
    file_size_bytes: int
    codec: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "video_format": self.video_format,
            "duration_seconds": round(self.duration_seconds, 3),
            "fps": round(self.fps, 3),
            "width": self.width,
            "height": self.height,
            "resolution": self.resolution,
            "total_frames": self.total_frames,
            "file_size_bytes": self.file_size_bytes,
            "codec": self.codec,
        }


def _probe_with_ffprobe(video_path: Path) -> Dict[str, Any]:
    """Inspect video stream metadata via ffprobe when available."""
    if not shutil.which("ffprobe"):
        return {}
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,nb_frames,duration:format=format_name,duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        return {}
    return {}


def _parse_rate(rate_str: Optional[str]) -> float:
    if not rate_str or "/" not in rate_str:
        return 0.0
    try:
        num, den = rate_str.split("/", 1)
        d = float(den)
        return float(num) / d if d > 0 else 0.0
    except Exception:
        return 0.0


def extract_video_metadata(
    video_path: Path,
    original_filename: Optional[str] = None,
) -> VideoMetadata:
    """Decode and extract verified video metadata using OpenCV with FFprobe fallback."""
    if not video_path.is_file():
        raise VideoValidationError("Video file does not exist.")

    file_size = video_path.stat().st_size
    if file_size <= 0:
        raise VideoValidationError("Uploaded video file is empty.")

    if file_size > settings.max_video_size_bytes:
        max_mb = settings.max_video_size_bytes / (1024 * 1024)
        raise VideoValidationError(
            f"Video exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    safe_name = sanitize_filename(original_filename or video_path.name, fallback="video.mp4")
    ext = Path(safe_name).suffix.lower() or video_path.suffix.lower()
    if ext not in settings.allowed_video_extensions:
        raise VideoValidationError(
            f"Unsupported video format '{ext or 'none'}'. Allowed: {', '.join(settings.allowed_video_extensions)}."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError("Unable to decode video file (corrupted or unsupported codec).")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Confirm at least 1 readable frame exists
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise VideoValidationError("Video contains no readable frames (empty or corrupted).")
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
    finally:
        cap.release()

    probe = _probe_with_ffprobe(video_path)
    streams = probe.get("streams") or []
    stream0 = streams[0] if streams else {}
    fmt_info = probe.get("format") or {}

    if fps <= 0.0 or fps > 240.0:
        probed_fps = _parse_rate(stream0.get("r_frame_rate"))
        fps = probed_fps if 0.0 < probed_fps <= 240.0 else 25.0

    if total_frames <= 0:
        try:
            total_frames = int(stream0.get("nb_frames") or 0)
        except Exception:
            total_frames = 0

    duration = 0.0
    if total_frames > 0 and fps > 0:
        duration = total_frames / fps
    else:
        try:
            duration = float(stream0.get("duration") or fmt_info.get("duration") or 0.0)
        except Exception:
            duration = 0.0

    if total_frames <= 0 and duration > 0 and fps > 0:
        total_frames = max(1, int(round(duration * fps)))
    elif total_frames <= 0:
        total_frames = 1

    codec = stream0.get("codec_name")
    video_format = ext.lstrip(".").upper()

    return VideoMetadata(
        filename=safe_name,
        video_format=video_format,
        duration_seconds=duration,
        fps=fps,
        width=width,
        height=height,
        resolution=f"{width}x{height}",
        total_frames=total_frames,
        file_size_bytes=file_size,
        codec=codec,
    )


def validate_video_file(
    video_path: Path,
    original_filename: Optional[str] = None,
) -> VideoMetadata:
    """Validate a video file and return its extracted VideoMetadata."""
    return extract_video_metadata(video_path, original_filename=original_filename)
