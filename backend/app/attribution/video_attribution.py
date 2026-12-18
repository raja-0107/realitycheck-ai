"""Phase 4: Video Origin & Tool Attribution Engine.

Supports MP4, AVI, MOV, MKV, and WEBM formats. Extracts FFprobe container and
stream metadata (video & audio streams inspected separately), embedded XMP, and
C2PA credentials, and reuses existing Phase 5/6 frame-level ML/forensic analysis.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from app.attribution.c2pa_verifier import verify_c2pa_credentials
from app.attribution.evidence_engine import correlate_attribution_evidence
from app.attribution.image_attribution import (
    MSG_AI_NOT_DETECTED_NO_TOOL,
    MSG_AI_TOOL_UNKNOWN,
    MSG_EDITOR_UNKNOWN,
)
from app.attribution.metadata_extractor import extract_video_metadata_attribution
from app.attribution.origin_predictor import build_origin_attribution_summary
from app.attribution.provenance_analyzer import analyze_provenance
from app.attribution.tool_database import (
    AI_DIGITAL_SOURCE_URIS,
    AI_GENERATION_TOOLS,
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
    EDITING_APPLICATIONS,
    SignatureMatch,
    detect_digital_source_type_ai,
    match_tool_signatures,
)
from app.core.config import settings
from app.utils.file_validation import sanitize_filename

if TYPE_CHECKING:
    from app.services.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class VideoAttributionValidationError(ValueError):
    """Raised when an uploaded video fails format, size, or container validation."""


def _validate_video_for_attribution(
    video_path: Path,
    original_filename: Optional[str] = None,
) -> Dict[str, Any]:
    if not video_path.is_file():
        raise VideoAttributionValidationError("Video file does not exist.")
    size = video_path.stat().st_size
    if size <= 0:
        raise VideoAttributionValidationError("Uploaded video file is empty.")
    if size > settings.max_video_size_bytes:
        max_mb = settings.max_video_size_bytes / (1024 * 1024)
        raise VideoAttributionValidationError(
            f"Video exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    safe_name = sanitize_filename(original_filename or video_path.name, fallback="video.mp4")
    ext = Path(safe_name).suffix.lower() or video_path.suffix.lower()
    if ext not in settings.allowed_attribution_video_extensions:
        raise VideoAttributionValidationError(
            f"Unsupported video format '{ext or 'none'}'. Allowed: {', '.join(settings.allowed_attribution_video_extensions)}."
        )
    return {"filename": safe_name, "extension": ext, "file_size_bytes": size}


def _run_frame_analysis_for_attribution(
    video_path: Path,
    original_filename: str,
    ext: str,
    registry: Optional["ModelRegistry"],
    artifact_dir: Optional[Path],
    analysis_id: str,
    sample_interval_seconds: float,
    max_frames: int,
) -> Dict[str, Any]:
    """Reuse existing Phase 6 video pipeline for MP4/AVI/MOV and shared Phase 5/6 frame tools for MKV/WEBM."""
    if ext in settings.allowed_video_extensions:
        from app.video_analysis.video_pipeline import analyze_video_file

        return analyze_video_file(
            video_path=video_path,
            original_filename=original_filename,
            sample_interval_seconds=sample_interval_seconds,
            max_frames=max_frames,
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=analysis_id,
            include_gemini=False,
        )

    # MKV / WEBM reuse OpenCV + frame_extractor + analyze_rgb_frame + aggregate_video_assessment
    import cv2

    from app.services.image_pipeline import analyze_rgb_frame
    from app.services.model_registry import get_model_registry
    from app.video_analysis.frame_extractor import extract_sampled_frames
    from app.video_analysis.metadata import VideoMetadata
    from app.video_analysis.video_assessment import aggregate_video_assessment

    resolved_registry = registry or get_model_registry()
    if resolved_registry.efficientnet.status == "uninitialized":
        resolved_registry.load_all()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoAttributionValidationError("Unable to decode video file (corrupted or unsupported codec).")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, first = cap.read()
        if not ok or first is None:
            raise VideoAttributionValidationError("Video contains no readable frames.")
        if width <= 0 or height <= 0:
            height, width = first.shape[:2]
    finally:
        cap.release()

    fps = fps if 0.0 < fps <= 240.0 else 25.0
    total_frames = total_frames if total_frames > 0 else 1
    duration = total_frames / fps

    vmeta = VideoMetadata(
        filename=original_filename,
        video_format=ext.lstrip(".").upper(),
        duration_seconds=duration,
        fps=fps,
        width=width,
        height=height,
        resolution=f"{width}x{height}",
        total_frames=total_frames,
        file_size_bytes=video_path.stat().st_size,
        codec=None,
    )

    frames_dir = (artifact_dir / "frames") if artifact_dir is not None else None
    sampled = extract_sampled_frames(
        video_path=video_path,
        metadata=vmeta,
        sample_interval_seconds=sample_interval_seconds,
        max_frames=max_frames,
        output_dir=frames_dir,
    )

    frame_results: List[Dict[str, Any]] = []
    for frame in sampled:
        f_dir = (artifact_dir / f"frame_{frame.frame_number:04d}") if artifact_dir else None
        p5 = analyze_rgb_frame(
            rgb_image=frame.rgb_image,
            registry=resolved_registry,
            artifact_dir=f_dir,
            frame_id=f"{analysis_id}_f{frame.frame_number:04d}",
            include_jpeg_analysis=False,
        )
        frame_results.append(
            {
                "frame_number": frame.frame_number,
                "timestamp_seconds": frame.timestamp_seconds,
                "timestamp_formatted": frame.timestamp_formatted,
                "ai_detection": p5["ai_detection"],
                "manipulation_detection": p5["manipulation_detection"],
                "forensic_findings": p5["forensic_analysis"],
                "overall_assessment": p5["overall_assessment"],
                "suspicious_indicator": bool(
                    p5["overall_assessment"].get("suspicious_indicator_present", False)
                ),
                "status": "completed",
            }
        )
        frame.rgb_image = None  # type: ignore[assignment]

    assessment = aggregate_video_assessment(
        frame_results=frame_results,
        sample_interval_seconds=sample_interval_seconds,
        total_video_frames=vmeta.total_frames,
        ai_model_loaded=resolved_registry.efficientnet.is_loaded,
        manipulation_model_loaded=resolved_registry.manipulation.is_loaded,
    )
    return {
        "analysis_id": analysis_id,
        "media_type": "video",
        "status": "completed",
        "video_information": vmeta.to_dict(),
        "analysis_summary": {
            "frames_extracted": assessment["frames_extracted"],
            "frames_analyzed": assessment["frames_analyzed"],
            "failed_frames": assessment["failed_frames"],
            "suspicious_frames": assessment["suspicious_frames"],
            "suspicious_ratio": assessment["suspicious_ratio"],
            "sample_interval_seconds": sample_interval_seconds,
            "overall_assessment": assessment["overall_assessment"]["label"],
        },
        "overall_assessment": assessment["overall_assessment"],
        "frame_results": frame_results,
        "limitations": assessment["limitations"],
    }


def _derive_video_classification(
    base_analysis: Dict[str, Any],
    digital_source_ai_uri: Optional[str],
    ai_matches: List[SignatureMatch],
) -> Dict[str, Any]:
    """Summarize frame-level ML predictions into video classification without altering raw scores."""
    frames = [f for f in (base_analysis.get("frame_results") or []) if f.get("status") == "completed"]
    ai_flagged = 0
    manip_flagged = 0
    ai_confs: List[float] = []
    manip_confs: List[float] = []
    ai_available = False
    manip_available = False

    for fr in frames:
        ai_det = fr.get("ai_detection") or {}
        if ai_det.get("status") == "completed":
            ai_available = True
            conf = float(ai_det.get("confidence") or 0.0)
            ai_confs.append(conf)
            ai_pred = str(ai_det.get("predicted_class") or "").strip().lower()
            ai_neg = any(neg in ai_pred for neg in ("real", "human", "authentic", "not ai", "non-ai"))
            if not ai_neg and "ai" in ai_pred and conf >= 0.5:
                ai_flagged += 1

        man_det = fr.get("manipulation_detection") or {}
        if man_det.get("status") == "completed":
            manip_available = True
            conf = float(man_det.get("confidence") or 0.0)
            manip_confs.append(conf)
            man_pred = str(man_det.get("predicted_class") or "").strip().lower()
            man_neg = any(
                neg in man_pred
                for neg in ("unmanipulated", "not manipulated", "non-manipulated", "authentic", "real", "original")
            )
            if not man_neg and ("manip" in man_pred or "tamper" in man_pred) and conf >= 0.5:
                manip_flagged += 1

    # Require multi-frame signal (or metadata DigitalSourceType/verified generator) rather than 1 isolated frame
    threshold_frames = 2 if len(frames) >= 2 else 1
    is_ai = ai_flagged >= threshold_frames
    is_manip = manip_flagged >= threshold_frames

    if not ai_available and digital_source_ai_uri:
        is_ai = True
    if not ai_available and any(
        m.match_strength in (ATTRIBUTION_STATUS_VERIFIED, ATTRIBUTION_STATUS_METADATA_MATCH)
        for m in ai_matches
    ):
        is_ai = True

    if is_ai and is_manip:
        classification = "AI-generated and manipulated"
    elif is_ai:
        classification = "AI-generated"
    elif is_manip:
        classification = "Manipulated"
    else:
        classification = "Real / Human-created"

    basis_parts: List[str] = []
    if ai_available:
        basis_parts.append(
            f"{ai_flagged} of {len(frames)} sampled frame(s) flagged as AI-generated."
        )
    else:
        basis_parts.append("Frame AI-detection classifier weights are not loaded.")
    if manip_available:
        basis_parts.append(
            f"{manip_flagged} of {len(frames)} sampled frame(s) flagged for manipulation."
        )
    else:
        basis_parts.append("Frame manipulation classifier weights are not loaded.")
    if digital_source_ai_uri:
        basis_parts.append(f"Container/XMP DigitalSourceType indicates algorithmic media ({digital_source_ai_uri}).")

    return {
        "classification": classification,
        "is_ai_generated": is_ai,
        "is_manipulated": is_manip,
        "frames_analyzed": len(frames),
        "ai_flagged_frames": ai_flagged,
        "manipulation_flagged_frames": manip_flagged,
        "ai_max_frame_confidence": round(max(ai_confs), 6) if ai_confs else None,
        "manipulation_max_frame_confidence": round(max(manip_confs), 6) if manip_confs else None,
        "basis": " ".join(basis_parts),
    }


def analyze_video_attribution(
    video_path: Path,
    original_filename: Optional[str] = None,
    registry: Optional["ModelRegistry"] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    sample_interval_seconds: float = 1.0,
    max_frames: int = 60,
    existing_analysis: Optional[Dict[str, Any]] = None,
    ffprobe_output: Optional[Dict[str, Any]] = None,
    c2pa_result: Optional[Dict[str, Any]] = None,
    c2pa_reader_factory: Optional[Any] = None,
    include_gemini: bool = False,
    gemini_api_key: Optional[str] = None,
    gemini_client_factory: Optional[Any] = None,
    include_groq: Optional[bool] = None,
    groq_api_key: Optional[str] = None,
    groq_client_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute full Phase 4 Video Attribution workflow without fabricating tool claims."""
    start_time = time.perf_counter()
    resolved_id = analysis_id or uuid.uuid4().hex

    vinfo = _validate_video_for_attribution(video_path, original_filename=original_filename)
    safe_name = vinfo["filename"]
    ext = vinfo["extension"]

    # 1. Extract FFprobe container + separate video/audio stream metadata + embedded XMP
    metadata = extract_video_metadata_attribution(
        video_path=video_path,
        original_filename=safe_name,
        ffprobe_output=ffprobe_output,
    )
    searchable_fields: Dict[str, str] = dict(metadata.get("searchable_fields") or {})

    # 2. Verify C2PA Content Credentials & provenance
    resolved_c2pa = c2pa_result or verify_c2pa_credentials(
        file_path=video_path,
        filename=safe_name,
        media_type="video",
        reader_factory=c2pa_reader_factory,
    )
    provenance_summary = analyze_provenance(metadata=metadata, c2pa_result=resolved_c2pa)

    # 3. Execute existing video frame analysis pipeline (unless pre-supplied)
    if existing_analysis is not None:
        base_analysis = existing_analysis
    else:
        base_analysis = _run_frame_analysis_for_attribution(
            video_path=video_path,
            original_filename=safe_name,
            ext=ext,
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=resolved_id,
            sample_interval_seconds=sample_interval_seconds,
            max_frames=max_frames,
        )

    # 4. Match documented video AI generators and video editing applications
    ai_matches = match_tool_signatures("video", searchable_fields, AI_GENERATION_TOOLS)
    editor_matches = match_tool_signatures("video", searchable_fields, EDITING_APPLICATIONS)
    digital_source_ai_uri = detect_digital_source_type_ai(searchable_fields)
    if not digital_source_ai_uri and resolved_c2pa.get("digital_source_type"):
        c2pa_dst = str(resolved_c2pa["digital_source_type"])
        if any(tok in c2pa_dst.lower() for tok in AI_DIGITAL_SOURCE_URIS):
            digital_source_ai_uri = c2pa_dst

    classification_info = _derive_video_classification(
        base_analysis=base_analysis,
        digital_source_ai_uri=digital_source_ai_uri,
        ai_matches=ai_matches,
    )

    # AI generation tool attribution
    if resolved_c2pa.get("verified") and resolved_c2pa.get("ai_generator"):
        ai_tool_attr = {
            "tool": resolved_c2pa["ai_generator"],
            "status": ATTRIBUTION_STATUS_VERIFIED,
            "evidence": [resolved_c2pa.get("summary") or "Verified C2PA video generator claim."],
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": f"Verified C2PA provenance identifies {resolved_c2pa['ai_generator']}.",
        }
    elif ai_matches:
        primary = ai_matches[0]
        ai_tool_attr = {
            "tool": primary.tool_name,
            "status": primary.match_strength,
            "evidence": [f"{m.reason} ({', '.join(m.matched_values[:2])})" for m in ai_matches],
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": f"Container or XMP metadata indicates {primary.tool_name} (not cryptographically verified).",
        }
    elif resolved_c2pa.get("status") == "UNVERIFIED_MANIFEST" and resolved_c2pa.get("unverified_ai_generator_claim"):
        claimed_tool = str(resolved_c2pa["unverified_ai_generator_claim"])
        ai_tool_attr = {
            "tool": claimed_tool,
            "status": ATTRIBUTION_STATUS_METADATA_MATCH,
            "evidence": [f"Embedded C2PA/JUMBF container metadata names '{claimed_tool}'."],
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": f"Embedded C2PA container bytes indicate {claimed_tool} (not cryptographically verified).",
        }
    elif classification_info["is_ai_generated"]:
        ai_tool_attr = {
            "tool": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [
                "No Sora, Veo, Runway, Kling, Pika, or Luma metadata or verified C2PA claim was found."
            ],
            "candidates": [],
            "summary": MSG_AI_TOOL_UNKNOWN,
        }
    else:
        ai_tool_attr = {
            "tool": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [],
            "candidates": [],
            "summary": MSG_AI_NOT_DETECTED_NO_TOOL,
        }

    # Video editing application attribution
    if resolved_c2pa.get("verified") and resolved_c2pa.get("editing_application"):
        editor_attr = {
            "application": resolved_c2pa["editing_application"],
            "status": ATTRIBUTION_STATUS_VERIFIED,
            "evidence": [resolved_c2pa.get("summary") or "Verified C2PA video editing claim."],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": f"Verified provenance records {resolved_c2pa['editing_application']}.",
            "caveat": "Verified provenance confirms the recorded tool action without judging editorial intent.",
        }
    elif editor_matches:
        primary_ed = editor_matches[0]
        editor_attr = {
            "application": primary_ed.tool_name,
            "status": primary_ed.match_strength,
            "evidence": [f"{m.reason} ({', '.join(m.matched_values[:2])})" for m in editor_matches],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": f"{primary_ed.tool_name}-related metadata was found in container/XMP tags.",
            "caveat": (
                f"Presence of {primary_ed.tool_name} metadata indicates export or processing history "
                "but does not independently prove malicious tampering."
            ),
        }
    elif resolved_c2pa.get("status") == "UNVERIFIED_MANIFEST" and resolved_c2pa.get("unverified_editing_claim"):
        claimed_ed = str(resolved_c2pa["unverified_editing_claim"])
        editor_attr = {
            "application": claimed_ed,
            "status": ATTRIBUTION_STATUS_METADATA_MATCH,
            "evidence": [f"Embedded C2PA/JUMBF container bytes reference '{claimed_ed}'."],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": f"{claimed_ed}-related claim extracted from embedded C2PA container bytes.",
            "caveat": f"Presence of unverified {claimed_ed} container metadata does not prove malicious tampering.",
        }
    else:
        editor_attr = {
            "application": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [
                "No video editing application signature (Premiere Pro, After Effects, CapCut, DaVinci Resolve, Final Cut Pro) was found."
            ],
            "candidates": [],
            "summary": MSG_EDITOR_UNKNOWN,
            "caveat": "Visual effects or frame-level anomalies cannot identify a specific video editor without metadata.",
        }

    # Separate stream inspection notes
    v_stream = metadata["video_stream"]
    a_stream = metadata["audio_stream"]
    forensic_findings: List[str] = [
        f"Container format: {metadata['container_format']}; format tags {'present' if metadata['format_tags'] else 'not found'}.",
        f"Video stream inspected separately: codec={v_stream.get('codec') or 'unknown'}, resolution={v_stream.get('width') or '?'}x{v_stream.get('height') or '?'}.",
        (
            f"Audio stream inspected separately: codec={a_stream.get('codec') or 'unknown'}, sample_rate={a_stream.get('sample_rate') or '?'} Hz."
            if a_stream.get("present")
            else "Audio stream inspected separately: no audio stream present."
        ),
        f"XMP metadata {'available' if metadata['xmp_present'] else 'not found'}.",
        f"C2PA credentials status: {resolved_c2pa.get('status', 'NOT_FOUND')}.",
        classification_info["basis"],
    ]

    ml_and_forensic_payload = {
        "analysis_summary": base_analysis.get("analysis_summary"),
        "overall_assessment": base_analysis.get("overall_assessment"),
        "frame_results": base_analysis.get("frame_results") or [],
        "limitations": base_analysis.get("limitations") or [],
    }
    metadata_for_correlation = dict(metadata)
    metadata_for_correlation["digital_source_type"] = digital_source_ai_uri

    evidence_correlation = correlate_attribution_evidence(
        media_type="video",
        classification_info=classification_info,
        ai_tool_attribution=ai_tool_attr,
        editing_app_attribution=editor_attr,
        metadata=metadata_for_correlation,
        c2pa_verification=resolved_c2pa,
        provenance_analysis=provenance_summary,
        ml_and_forensic_analysis=ml_and_forensic_payload,
        forensic_findings=forensic_findings,
    )

    origin_summary = build_origin_attribution_summary(
        media_type="video",
        classification_info=classification_info,
        ai_tool_attribution=ai_tool_attr,
        editing_app_attribution=editor_attr,
        metadata=metadata,
        c2pa_verification=resolved_c2pa,
        provenance_analysis=provenance_summary,
        filename=safe_name,
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    result = {
        "investigation_id": resolved_id,
        "media_type": "video",
        "status": "completed",
        "processing_time_ms": elapsed_ms,
        "file_information": base_analysis.get("video_information")
        or {
            "filename": safe_name,
            "video_format": metadata["container_format"],
            "file_size_bytes": vinfo["file_size_bytes"],
            "codec": v_stream.get("codec"),
        },
        "sha256": metadata["sha256"],
        "media_classification": classification_info,
        "ai_generation_attribution": ai_tool_attr,
        "editing_application_attribution": editor_attr,
        "origin_summary": origin_summary,
        "metadata_investigation": {
            "container_format": metadata["container_format"],
            "ffprobe_format_name": metadata["ffprobe_format_name"],
            "format_tags": metadata["format_tags"],
            "xmp_present": metadata["xmp_present"],
            "xmp_summary": metadata["xmp_summary"],
            "video_stream": v_stream,
            "audio_stream": a_stream,
            "digital_source_type": digital_source_ai_uri,
            "exiftool_used": metadata["exiftool_used"],
        },
        "c2pa_verification": resolved_c2pa,
        "provenance_analysis": provenance_summary,
        "evidence_correlation": evidence_correlation,
        "forensic_findings": forensic_findings,
        "ml_and_forensic_analysis": ml_and_forensic_payload,
    }
    should_explain = include_groq if include_groq is not None else include_gemini
    if should_explain:
        from app.attribution.attribution_explainer import explain_attribution_with_groq

        result["groq_attribution_explanation"] = explain_attribution_with_groq(
            result,
            api_key=groq_api_key if groq_api_key is not None else gemini_api_key,
            client_factory=groq_client_factory or gemini_client_factory,
        )
    return result
