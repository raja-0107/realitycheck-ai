"""Phase 5: Unified Image Analysis Pipeline shared across Image, Video, and Real-Time modules."""

from __future__ import annotations

import io
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

from app.explainability.visualizations import (
    EXPLAINABILITY_LIMITATIONS,
    VISUALIZATION_EXPLANATIONS,
    create_unet_overlay,
    generate_gradcam_for_registry,
)
from app.forensic.forensic_runner import run_all_forensics
from app.image_analysis.preprocessing import load_rgb_image_from_bytes
from app.services.evidence_aggregator import aggregate_image_evidence
from app.services.model_registry import ModelRegistry, get_model_registry
from app.utils.file_validation import ValidatedImageInfo, validate_image_bytes

logger = logging.getLogger(__name__)

# Optional Phase 8 Explainability hook (populated when explainability service is wired)
GradCamGeneratorFn = Callable[[ModelRegistry, np.ndarray, Optional[Path]], Dict[str, Any]]


def _save_mask_png(mask_array: np.ndarray, destination: Path) -> str:
    """Save a normalized [0, 1] 2D float mask as a PNG grayscale visualization."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    img_arr = np.clip(mask_array * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(img_arr, mode="L").save(destination, format="PNG")
    return destination.name


def _save_original_preview(rgb_image: np.ndarray, destination: Path) -> str:
    """Save normalized RGB preview image for side-by-side comparison and reports."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_image.astype(np.uint8), mode="RGB").save(
        destination, format="PNG"
    )
    return destination.name


def _execute_core_pipeline(
    image_bytes: bytes,
    rgb_image: np.ndarray,
    file_info: Dict[str, Any],
    analysis_id: str,
    registry: ModelRegistry,
    artifact_dir: Optional[Path] = None,
    include_jpeg_analysis: bool = True,
    include_exif: bool = True,
    gradcam_fn: Optional[GradCamGeneratorFn] = None,
) -> Dict[str, Any]:
    """Shared internal Phase 5 execution used by both image uploads and video/webcam frames."""
    start_time = time.perf_counter()

    if registry.efficientnet.status == "uninitialized":
        registry.load_all()

    original_preview_name: Optional[str] = None
    if artifact_dir is not None:
        original_preview_name = _save_original_preview(
            rgb_image, artifact_dir / "original_preview.png"
        )

    # 1. AI-generated image detection (EfficientNet-B0)
    ai_detection = registry.efficientnet.predict(rgb_image)

    # 2. Image manipulation classification
    manipulation_detection = registry.manipulation.predict(rgb_image)

    # 3. Optional U-Net suspicious region localization
    unet_raw = registry.unet.localize(rgb_image)
    mask_filename: Optional[str] = None
    unet_overlay_filename: Optional[str] = None
    if (
        unet_raw.get("unet_available")
        and unet_raw.get("mask_array") is not None
        and artifact_dir is not None
    ):
        mask_filename = _save_mask_png(
            unet_raw["mask_array"], artifact_dir / "unet_mask.png"
        )
        overlay_arr = create_unet_overlay(rgb_image, unet_raw["mask_array"])
        unet_overlay_filename = _save_original_preview(
            overlay_arr, artifact_dir / "unet_overlay.png"
        )

    # 4. Digital Forensics (ELA, EXIF, Noise, JPEG compression)
    forensic_bundle = run_all_forensics(
        image_bytes=image_bytes,
        rgb_image=rgb_image,
        output_dir=artifact_dir,
        include_jpeg_analysis=include_jpeg_analysis,
    )
    forensic_analysis = forensic_bundle["forensic_analysis"]
    if not include_exif:
        forensic_analysis["exif"] = {
            "status": "skipped",
            "exif_present": False,
            "caveats": ["EXIF metadata is not applicable to extracted video/camera frames."],
        }
    saved_forensic_files = forensic_bundle["saved_files"]

    # 5. Explainable AI (Grad-CAM + forensic explanations)
    explainability: Dict[str, Any] = {
        "gradcam_available": False,
        "heatmap_path": None,
        "overlay_path": None,
        "manipulation_heatmap_path": None,
        "manipulation_overlay_path": None,
        "target_model": None,
        "target_layer": None,
        "reason": "Grad-CAM visualization not requested for this run.",
        "unet_available": bool(unet_raw.get("unet_available")),
        "mask_path": mask_filename,
        "unet_overlay_path": unet_overlay_filename,
        "suspicious_area_ratio": unet_raw.get("suspicious_area_ratio"),
        "original_preview_path": original_preview_name,
        "ela_map_path": saved_forensic_files.get("ela_map"),
        "noise_map_path": saved_forensic_files.get("noise_map"),
        "fft_map_path": saved_forensic_files.get("fft_map"),
        "jpeg_ghost_map_path": saved_forensic_files.get("jpeg_ghost_map"),
        "copy_move_map_path": saved_forensic_files.get("copy_move_map"),
        "explanations": VISUALIZATION_EXPLANATIONS,
        "limitations": list(EXPLAINABILITY_LIMITATIONS),
    }

    if gradcam_fn is not None:
        try:
            gradcam_res = gradcam_fn(registry, rgb_image, artifact_dir)
            explainability.update(gradcam_res)
        except Exception as exc:
            logger.exception("Grad-CAM generation error inside image pipeline")
            explainability["gradcam_available"] = False
            explainability["reason"] = f"Grad-CAM generation failed ({type(exc).__name__})."

    # 6. Uncertainty-aware multi-source evidence aggregation
    aggregation = aggregate_image_evidence(
        ai_detection=ai_detection,
        manipulation_detection=manipulation_detection,
        forensic_analysis=forensic_analysis,
        unet_result=unet_raw,
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    return {
        "analysis_id": analysis_id,
        "media_type": "image",
        "status": "completed",
        "processing_time_ms": elapsed_ms,
        "file_information": file_info,
        "ai_detection": ai_detection,
        "manipulation_detection": manipulation_detection,
        "forensic_analysis": forensic_analysis,
        "explainability": explainability,
        "overall_assessment": {
            "label": aggregation["label"],
            "explanation": aggregation["explanation"],
            "suspicious_indicator_present": aggregation["suspicious_indicator_present"],
            "supporting_findings": aggregation["supporting_findings"],
        },
        "limitations": aggregation["limitations"],
    }


def _compute_image_origin_attribution(
    image_bytes: bytes,
    filename: str,
    analysis_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine metadata, C2PA, filename hints, and forensic/ML signals for origin attribution."""
    from app.attribution.c2pa_verifier import verify_c2pa_credentials
    from app.attribution.image_attribution import (
        _derive_image_classification,
        _evaluate_ai_tool_attribution,
        _evaluate_editing_app_attribution,
    )
    from app.attribution.metadata_extractor import extract_image_metadata
    from app.attribution.origin_predictor import build_origin_attribution_summary
    from app.attribution.provenance_analyzer import analyze_provenance
    from app.attribution.tool_database import (
        AI_DIGITAL_SOURCE_URIS,
        AI_GENERATION_TOOLS,
        EDITING_APPLICATIONS,
        detect_digital_source_type_ai,
        match_tool_signatures,
    )

    try:
        metadata = extract_image_metadata(image_bytes=image_bytes, filename=filename)
        searchable_fields = dict(metadata.get("searchable_fields") or {})
        c2pa_res = verify_c2pa_credentials(
            raw_bytes=image_bytes,
            filename=filename,
            media_type="image",
        )
        provenance_summary = analyze_provenance(metadata=metadata, c2pa_result=c2pa_res)
        ai_matches = match_tool_signatures("image", searchable_fields, AI_GENERATION_TOOLS)
        editor_matches = match_tool_signatures("image", searchable_fields, EDITING_APPLICATIONS)
        digital_source_ai_uri = detect_digital_source_type_ai(searchable_fields)
        if not digital_source_ai_uri and c2pa_res.get("digital_source_type"):
            c2pa_dst = str(c2pa_res["digital_source_type"])
            if any(tok in c2pa_dst.lower() for tok in AI_DIGITAL_SOURCE_URIS):
                digital_source_ai_uri = c2pa_dst

        classification_info = _derive_image_classification(
            ai_detection=analysis_result.get("ai_detection") or {},
            manipulation_detection=analysis_result.get("manipulation_detection") or {},
            forensic_analysis=analysis_result.get("forensic_analysis") or {},
            digital_source_ai_uri=digital_source_ai_uri,
            ai_tool_matches=ai_matches,
        )
        ai_tool_attr = _evaluate_ai_tool_attribution(
            metadata=metadata,
            classification_info=classification_info,
            ai_matches=ai_matches,
            digital_source_ai_uri=digital_source_ai_uri,
            c2pa_result=c2pa_res,
        )
        editor_attr = _evaluate_editing_app_attribution(
            metadata=metadata,
            editor_matches=editor_matches,
            c2pa_result=c2pa_res,
        )
        return build_origin_attribution_summary(
            media_type="image",
            classification_info=classification_info,
            ai_tool_attribution=ai_tool_attr,
            editing_app_attribution=editor_attr,
            metadata=metadata,
            c2pa_verification=c2pa_res,
            provenance_analysis=provenance_summary,
            forensic_analysis=analysis_result.get("forensic_analysis") or {},
            filename=filename,
        )
    except Exception as exc:
        logger.warning("Origin attribution enrichment fell back due to %s: %s", type(exc).__name__, exc)
        file_info = analysis_result.get("file_information") or {}
        fallback_meta = {
            "filename": filename,
            "container_format": file_info.get("format") or "IMAGE",
            "dimensions": {"width": file_info.get("width") or 0, "height": file_info.get("height") or 0},
            "exif_present": False,
            "exif_fields": {},
        }
        return build_origin_attribution_summary(
            media_type="image",
            classification_info={
                "classification": (analysis_result.get("overall_assessment") or {}).get("label") or "Analyzed Image",
                "is_ai_generated": "ai" in str((analysis_result.get("ai_detection") or {}).get("predicted_class") or "").lower(),
                "is_manipulated": "manip" in str((analysis_result.get("manipulation_detection") or {}).get("predicted_class") or "").lower(),
            },
            ai_tool_attribution={},
            editing_app_attribution={},
            metadata=fallback_meta,
            c2pa_verification={"status": "NOT_FOUND", "verified": False, "c2pa_present": False},
            provenance_analysis={"provenance_status": "NONE"},
            forensic_analysis=analysis_result.get("forensic_analysis") or {},
            filename=filename,
        )


def analyze_image_bytes(
    image_bytes: bytes,
    filename: Optional[str] = "upload.jpg",
    registry: Optional[ModelRegistry] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    gradcam_fn: Optional[GradCamGeneratorFn] = None,
    enable_gradcam: bool = True,
    include_gemini: bool = False,
) -> Dict[str, Any]:
    """Validate and analyze an uploaded image through the complete Phase 5 pipeline."""
    validated: ValidatedImageInfo = validate_image_bytes(image_bytes, filename)
    rgb_image = load_rgb_image_from_bytes(image_bytes)
    resolved_id = analysis_id or uuid.uuid4().hex
    resolved_registry = registry or get_model_registry()
    resolved_gradcam = gradcam_fn or (
        generate_gradcam_for_registry if enable_gradcam else None
    )

    file_info = {
        "filename": validated.original_filename,
        "format": validated.image_format,
        "width": validated.width,
        "height": validated.height,
        "file_size_bytes": validated.file_size_bytes,
    }

    result = _execute_core_pipeline(
        image_bytes=image_bytes,
        rgb_image=rgb_image,
        file_info=file_info,
        analysis_id=resolved_id,
        registry=resolved_registry,
        artifact_dir=artifact_dir,
        include_jpeg_analysis=True,
        include_exif=True,
        gradcam_fn=resolved_gradcam,
    )
    result["origin_attribution"] = _compute_image_origin_attribution(
        image_bytes=image_bytes,
        filename=validated.original_filename,
        analysis_result=result,
    )
    if include_gemini:
        from app.services.groq_explainer import explain_analysis_with_groq

        groq_out = explain_analysis_with_groq(result, artifact_dir=artifact_dir)
        result["groq_explanation"] = groq_out
        result["gemini_explanation"] = groq_out
    return result


def analyze_rgb_frame(
    rgb_image: np.ndarray,
    registry: Optional[ModelRegistry] = None,
    artifact_dir: Optional[Path] = None,
    frame_id: Optional[str] = None,
    gradcam_fn: Optional[GradCamGeneratorFn] = None,
    include_jpeg_analysis: bool = False,
) -> Dict[str, Any]:
    """Analyze a decoded RGB frame (from video or webcam) using the Phase 5 image pipeline."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB frame (H, W, 3), got shape {rgb_image.shape}.")

    buf = io.BytesIO()
    Image.fromarray(rgb_image.astype(np.uint8), mode="RGB").save(
        buf, format="JPEG", quality=92
    )
    frame_bytes = buf.getvalue()

    h, w = rgb_image.shape[:2]
    resolved_id = frame_id or uuid.uuid4().hex
    resolved_registry = registry or get_model_registry()

    file_info = {
        "filename": f"{resolved_id}.jpg",
        "format": "JPEG",
        "width": int(w),
        "height": int(h),
        "file_size_bytes": len(frame_bytes),
    }

    return _execute_core_pipeline(
        image_bytes=frame_bytes,
        rgb_image=rgb_image,
        file_info=file_info,
        analysis_id=resolved_id,
        registry=resolved_registry,
        artifact_dir=artifact_dir,
        include_jpeg_analysis=include_jpeg_analysis,
        include_exif=False,
        gradcam_fn=gradcam_fn,
    )
