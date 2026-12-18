"""Phase 6: Video analysis pipeline reusing the Phase 5 unified image pipeline per frame."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.explainability.visualizations import generate_gradcam_for_registry
from app.services.image_pipeline import GradCamGeneratorFn, analyze_rgb_frame
from app.services.model_registry import ModelRegistry, get_model_registry
from app.video_analysis.frame_extractor import extract_sampled_frames
from app.video_analysis.metadata import validate_video_file
from app.video_analysis.video_assessment import aggregate_video_assessment

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]


def analyze_video_file(
    video_path: Path,
    original_filename: Optional[str] = None,
    sample_interval_seconds: float = 1.0,
    max_frames: int = 120,
    registry: Optional[ModelRegistry] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    gradcam_fn: Optional[GradCamGeneratorFn] = None,
    enable_gradcam: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
    include_gemini: bool = False,
) -> Dict[str, Any]:
    """Validate a video, extract sampled frames, and analyze each via Phase 5."""
    start_time = time.perf_counter()
    resolved_id = analysis_id or uuid.uuid4().hex
    resolved_registry = registry or get_model_registry()
    resolved_gradcam = gradcam_fn or (
        generate_gradcam_for_registry if enable_gradcam else None
    )

    if resolved_registry.efficientnet.status == "uninitialized":
        resolved_registry.load_all()

    metadata = validate_video_file(video_path, original_filename=original_filename)

    frames_dir = (artifact_dir / "frames") if artifact_dir is not None else None
    sampled_frames = extract_sampled_frames(
        video_path=video_path,
        metadata=metadata,
        sample_interval_seconds=sample_interval_seconds,
        max_frames=max_frames,
        output_dir=frames_dir,
    )

    total_sampled = len(sampled_frames)
    frame_results: List[Dict[str, Any]] = []
    timeline: List[Dict[str, Any]] = []

    for idx, frame in enumerate(sampled_frames, start=1):
        frame_artifact_dir: Optional[Path] = None
        if artifact_dir is not None:
            frame_artifact_dir = artifact_dir / f"frame_{frame.frame_number:04d}"

        try:
            phase5_res = analyze_rgb_frame(
                rgb_image=frame.rgb_image,
                registry=resolved_registry,
                artifact_dir=frame_artifact_dir,
                frame_id=f"{resolved_id}_f{frame.frame_number:04d}",
                gradcam_fn=resolved_gradcam,
                include_jpeg_analysis=False,
            )

            suspicious = bool(
                phase5_res["overall_assessment"].get("suspicious_indicator_present", False)
            )
            preview_rel = (
                f"frames/{frame.preview_filename}" if frame.preview_filename else None
            )

            # Scope relative artifact names to this frame's subfolder if saved
            explain_block = dict(phase5_res["explainability"])
            frame_prefix = f"frame_{frame.frame_number:04d}/" if frame_artifact_dir else ""
            for key in (
                "heatmap_path",
                "overlay_path",
                "manipulation_heatmap_path",
                "manipulation_overlay_path",
                "mask_path",
                "unet_overlay_path",
                "original_preview_path",
                "ela_map_path",
                "noise_map_path",
            ):
                if explain_block.get(key):
                    explain_block[key] = f"{frame_prefix}{explain_block[key]}"

            frame_entry: Dict[str, Any] = {
                "frame_number": frame.frame_number,
                "source_frame_index": frame.source_frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "timestamp_formatted": frame.timestamp_formatted,
                "preview_path": preview_rel,
                "ai_detection": phase5_res["ai_detection"],
                "manipulation_detection": phase5_res["manipulation_detection"],
                "forensic_findings": phase5_res["forensic_analysis"],
                "explainability": explain_block,
                "overall_assessment": phase5_res["overall_assessment"],
                "suspicious_indicator": suspicious,
                "status": "completed",
                "error": None,
            }
        except Exception as exc:
            logger.exception("Frame %s analysis failed", frame.frame_number)
            frame_entry = {
                "frame_number": frame.frame_number,
                "source_frame_index": frame.source_frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "timestamp_formatted": frame.timestamp_formatted,
                "preview_path": (
                    f"frames/{frame.preview_filename}" if frame.preview_filename else None
                ),
                "ai_detection": {"status": "failed"},
                "manipulation_detection": {"status": "failed"},
                "forensic_findings": {},
                "explainability": {"gradcam_available": False, "unet_available": False},
                "overall_assessment": {
                    "label": "Analysis incomplete",
                    "explanation": f"Frame processing error ({type(exc).__name__}).",
                },
                "suspicious_indicator": False,
                "status": "failed",
                "error": f"Frame analysis failed ({type(exc).__name__}).",
            }
        finally:
            # Release frame pixels promptly to keep memory low
            frame.rgb_image = None  # type: ignore[assignment]

        frame_results.append(frame_entry)
        timeline.append(
            {
                "frame_number": frame_entry["frame_number"],
                "timestamp_seconds": frame_entry["timestamp_seconds"],
                "timestamp_formatted": frame_entry["timestamp_formatted"],
                "preview_path": frame_entry["preview_path"],
                "ai_predicted_class": frame_entry["ai_detection"].get("predicted_class"),
                "ai_confidence": frame_entry["ai_detection"].get("confidence"),
                "manipulation_predicted_class": frame_entry["manipulation_detection"].get(
                    "predicted_class"
                ),
                "manipulation_confidence": frame_entry["manipulation_detection"].get(
                    "confidence"
                ),
                "ela_indicator": (
                    (frame_entry["forensic_findings"].get("ela") or {}).get(
                        "indicator_level"
                    )
                ),
                "noise_indicator": (
                    (frame_entry["forensic_findings"].get("noise_analysis") or {}).get(
                        "indicator_level"
                    )
                ),
                "suspicious_indicator": frame_entry["suspicious_indicator"],
                "status": frame_entry["status"],
            }
        )

        if progress_callback is not None:
            progress_callback(idx, total_sampled)

    assessment = aggregate_video_assessment(
        frame_results=frame_results,
        sample_interval_seconds=sample_interval_seconds,
        total_video_frames=metadata.total_frames,
        ai_model_loaded=resolved_registry.efficientnet.is_loaded,
        manipulation_model_loaded=resolved_registry.manipulation.is_loaded,
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    result: Dict[str, Any] = {
        "analysis_id": resolved_id,
        "media_type": "video",
        "status": "completed",
        "processing_time_ms": elapsed_ms,
        "video_information": metadata.to_dict(),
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
        "video_timeline": timeline,
        "frame_results": frame_results,
        "limitations": assessment["limitations"],
    }
    result["origin_attribution"] = _compute_video_origin_attribution(
        video_path=video_path,
        filename=metadata.filename,
        analysis_result=result,
    )
    if include_gemini:
        from app.services.groq_explainer import explain_analysis_with_groq

        groq_out = explain_analysis_with_groq(result, artifact_dir=artifact_dir)
        result["groq_explanation"] = groq_out
        result["gemini_explanation"] = groq_out
    return result


def _compute_video_origin_attribution(
    video_path: Path,
    filename: str,
    analysis_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine video container tags, C2PA, filename hints, and frame ML signals for origin prediction."""
    from app.attribution.c2pa_verifier import verify_c2pa_credentials
    from app.attribution.metadata_extractor import extract_video_metadata_attribution
    from app.attribution.origin_predictor import build_origin_attribution_summary
    from app.attribution.provenance_analyzer import analyze_provenance
    from app.attribution.tool_database import (
        AI_DIGITAL_SOURCE_URIS,
        AI_GENERATION_TOOLS,
        ATTRIBUTION_STATUS_METADATA_MATCH,
        ATTRIBUTION_STATUS_VERIFIED,
        EDITING_APPLICATIONS,
        detect_digital_source_type_ai,
        match_tool_signatures,
    )
    from app.attribution.video_attribution import _derive_video_classification

    try:
        metadata = extract_video_metadata_attribution(
            video_path=video_path,
            original_filename=filename,
        )
        searchable_fields = dict(metadata.get("searchable_fields") or {})
        c2pa_res = verify_c2pa_credentials(
            file_path=video_path,
            filename=filename,
            media_type="video",
        )
        provenance_summary = analyze_provenance(metadata=metadata, c2pa_result=c2pa_res)
        ai_matches = match_tool_signatures("video", searchable_fields, AI_GENERATION_TOOLS)
        editor_matches = match_tool_signatures("video", searchable_fields, EDITING_APPLICATIONS)
        digital_source_ai_uri = detect_digital_source_type_ai(searchable_fields)
        if not digital_source_ai_uri and c2pa_res.get("digital_source_type"):
            c2pa_dst = str(c2pa_res["digital_source_type"])
            if any(tok in c2pa_dst.lower() for tok in AI_DIGITAL_SOURCE_URIS):
                digital_source_ai_uri = c2pa_dst

        classification_info = _derive_video_classification(
            base_analysis=analysis_result,
            digital_source_ai_uri=digital_source_ai_uri,
            ai_matches=ai_matches,
        )

        ai_tool_attr: Dict[str, Any] = {}
        if c2pa_res.get("verified") and c2pa_res.get("ai_generator"):
            ai_tool_attr = {
                "tool": c2pa_res["ai_generator"],
                "status": ATTRIBUTION_STATUS_VERIFIED,
                "evidence": [c2pa_res.get("summary") or "Verified C2PA video generator claim."],
                "candidates": [m.to_dict() for m in ai_matches],
                "summary": f"Verified C2PA provenance identifies {c2pa_res['ai_generator']}.",
            }
        elif ai_matches:
            primary = ai_matches[0]
            ai_tool_attr = {
                "tool": primary.tool_name,
                "status": primary.match_strength,
                "evidence": [f"{m.reason} ({', '.join(m.matched_values[:2])})" for m in ai_matches],
                "candidates": [m.to_dict() for m in ai_matches],
                "summary": f"Container or XMP metadata indicates {primary.tool_name}.",
            }

        editor_attr: Dict[str, Any] = {}
        if c2pa_res.get("verified") and c2pa_res.get("editing_application"):
            editor_attr = {
                "application": c2pa_res["editing_application"],
                "status": ATTRIBUTION_STATUS_VERIFIED,
                "evidence": [c2pa_res.get("summary") or "Verified C2PA video editing claim."],
                "candidates": [m.to_dict() for m in editor_matches],
                "summary": f"Verified provenance records {c2pa_res['editing_application']}.",
            }
        elif editor_matches:
            primary_ed = editor_matches[0]
            editor_attr = {
                "application": primary_ed.tool_name,
                "status": primary_ed.match_strength,
                "evidence": [f"{m.reason} ({', '.join(m.matched_values[:2])})" for m in editor_matches],
                "candidates": [m.to_dict() for m in editor_matches],
                "summary": f"{primary_ed.tool_name}-related metadata was found in container/XMP tags.",
            }

        return build_origin_attribution_summary(
            media_type="video",
            classification_info=classification_info,
            ai_tool_attribution=ai_tool_attr,
            editing_app_attribution=editor_attr,
            metadata=metadata,
            c2pa_verification=c2pa_res,
            provenance_analysis=provenance_summary,
            filename=filename,
        )
    except Exception as exc:
        logger.warning("Video origin attribution fallback triggered (%s): %s", type(exc).__name__, exc)
        vid_info = analysis_result.get("video_information") or {}
        fallback_meta = {
            "filename": filename,
            "container_format": vid_info.get("video_format") or "VIDEO",
            "format_tags": {},
            "video_stream": {
                "present": True,
                "width": vid_info.get("width") or 0,
                "height": vid_info.get("height") or 0,
                "codec": vid_info.get("codec"),
            },
            "audio_stream": {"present": False},
        }
        return build_origin_attribution_summary(
            media_type="video",
            classification_info={
                "classification": (analysis_result.get("overall_assessment") or {}).get("label") or "Analyzed Video",
                "is_ai_generated": False,
                "is_manipulated": False,
            },
            ai_tool_attribution={},
            editing_app_attribution={},
            metadata=fallback_meta,
            c2pa_verification={"status": "NOT_FOUND", "verified": False, "c2pa_present": False},
            provenance_analysis={"provenance_status": "NONE"},
            filename=filename,
        )
