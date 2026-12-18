"""Phase 6 & Phase 7 Video Analysis package."""

from app.video_analysis.frame_extractor import ExtractedFrame, extract_sampled_frames
from app.video_analysis.metadata import (
    VideoMetadata,
    VideoValidationError,
    extract_video_metadata,
    validate_video_file,
)
from app.video_analysis.realtime_analyzer import (
    CameraUnavailableError,
    RealtimeAnalysisSession,
    RealtimeConfig,
    analyze_live_frame_bytes,
    capture_single_camera_frame,
    resize_frame_if_needed,
)
from app.video_analysis.video_assessment import aggregate_video_assessment
from app.video_analysis.video_pipeline import analyze_video_file

__all__ = [
    "CameraUnavailableError",
    "ExtractedFrame",
    "RealtimeAnalysisSession",
    "RealtimeConfig",
    "VideoMetadata",
    "VideoValidationError",
    "aggregate_video_assessment",
    "analyze_live_frame_bytes",
    "analyze_video_file",
    "capture_single_camera_frame",
    "extract_sampled_frames",
    "extract_video_metadata",
    "resize_frame_if_needed",
    "validate_video_file",
]
