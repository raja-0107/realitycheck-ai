"""Phase 6: Configurable video frame sampling and timestamp extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from app.video_analysis.metadata import VideoMetadata, VideoValidationError


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS.mmm string."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


@dataclass
class ExtractedFrame:
    """Single sampled video frame with exact frame number and timestamp."""

    frame_number: int          # 1-based index among extracted frames
    source_frame_index: int    # 0-based frame index inside original video
    timestamp_seconds: float
    timestamp_formatted: str
    rgb_image: np.ndarray
    preview_filename: Optional[str] = None


def extract_sampled_frames(
    video_path: Path,
    metadata: VideoMetadata,
    sample_interval_seconds: float = 1.0,
    max_frames: int = 120,
    output_dir: Optional[Path] = None,
) -> List[ExtractedFrame]:
    """Extract frames at configurable time intervals while preserving original timestamps."""
    if sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be positive.")
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError("Unable to open video for frame extraction.")

    fps = metadata.fps if metadata.fps > 0 else 25.0
    frame_step = max(1, int(round(fps * sample_interval_seconds)))

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    extracted: List[ExtractedFrame] = []
    source_idx = 0

    try:
        while len(extracted) < max_frames:
            ok, bgr_frame = cap.read()
            if not ok or bgr_frame is None:
                break

            if source_idx % frame_step == 0:
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if source_idx == 0:
                    timestamp_sec = 0.0
                elif pos_msec > 0.0:
                    timestamp_sec = pos_msec / 1000.0
                else:
                    timestamp_sec = source_idx / fps

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                seq_num = len(extracted) + 1
                preview_name: Optional[str] = None

                if output_dir is not None:
                    preview_name = f"frame_{seq_num:04d}.jpg"
                    thumb = Image.fromarray(rgb_frame, mode="RGB")
                    thumb.thumbnail((640, 640), Image.Resampling.BILINEAR)
                    thumb.save(output_dir / preview_name, format="JPEG", quality=85)

                extracted.append(
                    ExtractedFrame(
                        frame_number=seq_num,
                        source_frame_index=source_idx,
                        timestamp_seconds=round(timestamp_sec, 3),
                        timestamp_formatted=format_timestamp(timestamp_sec),
                        rgb_image=rgb_frame,
                        preview_filename=preview_name,
                    )
                )

            source_idx += 1
    finally:
        cap.release()

    if not extracted:
        raise VideoValidationError("No frames could be extracted from the video.")

    return extracted
