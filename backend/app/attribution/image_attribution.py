"""Phase 2: Image Origin & Tool Attribution Engine.

Investigates uploaded images using metadata (EXIF, XMP, PNG chunks, WebP chunks,
IPTC, embedded C2PA markers) alongside existing TensorFlow detection models and
forensic analysis without modifying any model architecture or prediction logic.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from app.attribution.c2pa_verifier import verify_c2pa_credentials
from app.attribution.evidence_engine import correlate_attribution_evidence
from app.attribution.metadata_extractor import (
    _detect_container_format,
    extract_image_metadata,
)
from app.attribution.origin_predictor import build_origin_attribution_summary
from app.attribution.provenance_analyzer import analyze_provenance
from app.attribution.tool_database import (
    AI_DIGITAL_SOURCE_URIS,
    AI_GENERATION_TOOLS,
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_POSSIBLE_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
    EDITING_APPLICATIONS,
    SignatureMatch,
    detect_digital_source_type_ai,
    match_tool_signatures,
)

if TYPE_CHECKING:
    from app.services.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

MSG_AI_TOOL_UNKNOWN = (
    "AI-generated media detected, but the exact generation tool could not be verified."
)
MSG_AI_NOT_DETECTED_NO_TOOL = (
    "No AI generation tool metadata or provenance indicators were identified."
)
MSG_EDITOR_UNKNOWN = (
    "Editing application could not be identified from the available evidence."
)


def _derive_image_classification(
    ai_detection: Dict[str, Any],
    manipulation_detection: Dict[str, Any],
    forensic_analysis: Dict[str, Any],
    digital_source_ai_uri: Optional[str],
    ai_tool_matches: List[SignatureMatch],
) -> Dict[str, Any]:
    """Determine overall image media classification without altering raw ML scores."""
    ai_done = ai_detection.get("status") == "completed"
    manip_done = manipulation_detection.get("status") == "completed"

    ai_pred = str(ai_detection.get("predicted_class") or "").strip().lower()
    ai_conf = float(ai_detection.get("confidence") or 0.0) if ai_done else None
    manip_pred = str(manipulation_detection.get("predicted_class") or "").strip().lower()
    manip_conf = float(manipulation_detection.get("confidence") or 0.0) if manip_done else None

    ai_negative = any(neg in ai_pred for neg in ("real", "human", "authentic", "not ai", "non-ai"))
    manip_negative = any(
        neg in manip_pred
        for neg in ("unmanipulated", "not manipulated", "non-manipulated", "authentic", "real", "original")
    )

    is_ai = bool(ai_done and not ai_negative and "ai" in ai_pred and (ai_conf or 0.0) >= 0.5)
    is_manip = bool(
        manip_done and not manip_negative and ("manip" in manip_pred or "tamper" in manip_pred) and (manip_conf or 0.0) >= 0.5
    )

    if not ai_done and digital_source_ai_uri:
        is_ai = True
    if not ai_done and any(m.match_strength in (ATTRIBUTION_STATUS_VERIFIED, ATTRIBUTION_STATUS_METADATA_MATCH) for m in ai_tool_matches):
        is_ai = True

    ela_level = str(((forensic_analysis.get("ela") or {}).get("indicator_level") or "")).lower()
    noise_level = str(((forensic_analysis.get("noise_analysis") or {}).get("indicator_level") or "")).lower()
    forensic_manip_hint = ela_level == "elevated" and noise_level == "elevated"

    if is_ai and is_manip:
        classification = "AI-generated and manipulated"
    elif is_ai:
        classification = "AI-generated"
    elif is_manip:
        classification = "Manipulated"
    elif ai_done and manip_done:
        classification = "Real / Human-created"
    elif forensic_manip_hint:
        classification = "Manipulated"
    else:
        classification = "Real / Human-created"

    basis_parts: List[str] = []
    if ai_done:
        basis_parts.append(f"AI detector predicted '{ai_detection.get('predicted_class')}' ({ai_conf:.1%}).")
    else:
        basis_parts.append(f"AI detector unavailable ({ai_detection.get('reason') or ai_detection.get('status')}).")
    if manip_done:
        basis_parts.append(
            f"Manipulation detector predicted '{manipulation_detection.get('predicted_class')}' ({manip_conf:.1%})."
        )
    else:
        basis_parts.append(
            f"Manipulation detector unavailable ({manipulation_detection.get('reason') or manipulation_detection.get('status')})."
        )
    if digital_source_ai_uri:
        basis_parts.append(f"Metadata DigitalSourceType indicates algorithmic media ({digital_source_ai_uri}).")

    return {
        "classification": classification,
        "is_ai_generated": is_ai,
        "is_manipulated": is_manip,
        "ai_model_prediction": ai_detection.get("predicted_class"),
        "ai_model_confidence": ai_detection.get("confidence"),
        "manipulation_model_prediction": manipulation_detection.get("predicted_class"),
        "manipulation_model_confidence": manipulation_detection.get("confidence"),
        "basis": " ".join(basis_parts),
    }


def _evaluate_ai_tool_attribution(
    metadata: Dict[str, Any],
    classification_info: Dict[str, Any],
    ai_matches: List[SignatureMatch],
    digital_source_ai_uri: Optional[str],
    c2pa_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve AI generation tool identity using documented evidence only."""
    if c2pa_result and c2pa_result.get("verified") and c2pa_result.get("ai_generator"):
        return {
            "tool": c2pa_result["ai_generator"],
            "status": ATTRIBUTION_STATUS_VERIFIED,
            "evidence": [c2pa_result.get("summary") or "Verified C2PA Content Credentials generator claim."],
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": f"Verified provenance identifies {c2pa_result['ai_generator']} as the generation tool.",
        }

    if ai_matches:
        primary = ai_matches[0]
        evidence_lines = [
            f"{m.reason} (values: {', '.join(m.matched_values[:2])})" for m in ai_matches
        ]
        if digital_source_ai_uri:
            evidence_lines.append(f"IPTC/XMP DigitalSourceType: {digital_source_ai_uri}")
        return {
            "tool": primary.tool_name,
            "status": primary.match_strength,
            "evidence": evidence_lines,
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": (
                f"Available metadata indicates {primary.tool_name}, though metadata alone is not "
                "independently cryptographically verified."
            ),
        }

    if c2pa_result and c2pa_result.get("status") == "UNVERIFIED_MANIFEST" and c2pa_result.get("unverified_ai_generator_claim"):
        claimed_tool = str(c2pa_result["unverified_ai_generator_claim"])
        return {
            "tool": claimed_tool,
            "status": ATTRIBUTION_STATUS_METADATA_MATCH,
            "evidence": [
                f"Embedded C2PA/JUMBF container metadata names '{claimed_tool}' (cryptographic signature not verified locally)."
            ],
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": (
                f"Embedded C2PA container metadata indicates {claimed_tool}, though cryptographic signature verification could not confirm it."
            ),
        }

    is_ai = bool(classification_info.get("is_ai_generated"))
    if digital_source_ai_uri:
        return {
            "tool": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [
                f"XMP/IPTC DigitalSourceType indicates algorithmic media ({digital_source_ai_uri}), without naming a specific generator."
            ],
            "candidates": [],
            "summary": MSG_AI_TOOL_UNKNOWN,
        }

    if is_ai:
        return {
            "tool": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [
                "No AI platform metadata (EXIF, XMP, PNG generation parameters, or C2PA) was found."
            ],
            "candidates": [],
            "summary": MSG_AI_TOOL_UNKNOWN,
        }

    return {
        "tool": "Unknown",
        "status": ATTRIBUTION_STATUS_UNKNOWN,
        "evidence": [],
        "candidates": [],
        "summary": MSG_AI_NOT_DETECTED_NO_TOOL,
    }


def _evaluate_editing_app_attribution(
    metadata: Dict[str, Any],
    editor_matches: List[SignatureMatch],
    c2pa_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve editing application identity strictly from metadata/provenance evidence."""
    if c2pa_result and c2pa_result.get("verified") and c2pa_result.get("editing_application"):
        return {
            "application": c2pa_result["editing_application"],
            "status": ATTRIBUTION_STATUS_VERIFIED,
            "evidence": [c2pa_result.get("summary") or "Verified C2PA editing action claim."],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": (
                f"Verified C2PA provenance records {c2pa_result['editing_application']}."
            ),
            "caveat": "Verified provenance confirms the declared software action but does not determine editorial intent.",
        }

    if editor_matches:
        primary = editor_matches[0]
        evidence_lines = [
            f"{m.reason} (values: {', '.join(m.matched_values[:2])})" for m in editor_matches
        ]
        return {
            "application": primary.tool_name,
            "status": primary.match_strength,
            "evidence": evidence_lines,
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": (
                f"{primary.tool_name}-related application information was found in metadata."
            ),
            "caveat": (
                f"Presence of {primary.tool_name} metadata does not independently prove that "
                f"{primary.tool_name} performed manipulation; metadata can reflect routine export or prior processing."
            ),
        }

    if c2pa_result and c2pa_result.get("status") == "UNVERIFIED_MANIFEST" and c2pa_result.get("unverified_editing_claim"):
        claimed_ed = str(c2pa_result["unverified_editing_claim"])
        return {
            "application": claimed_ed,
            "status": ATTRIBUTION_STATUS_METADATA_MATCH,
            "evidence": [
                f"Embedded C2PA/JUMBF container metadata references '{claimed_ed}' (not cryptographically verified)."
            ],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": f"{claimed_ed}-related application claim was extracted from embedded C2PA container bytes.",
            "caveat": (
                f"Presence of unverified {claimed_ed} container metadata does not independently prove malicious tampering."
            ),
        }

    return {
        "application": "Unknown",
        "status": ATTRIBUTION_STATUS_UNKNOWN,
        "evidence": [
            "No editing application signature was found in EXIF Software, XMP CreatorTool/History, or C2PA fields."
        ],
        "candidates": [],
        "summary": MSG_EDITOR_UNKNOWN,
        "caveat": "Visual anomalies (such as elevated ELA or manipulation scores) cannot identify an editing program without metadata or provenance.",
    }


def analyze_image_attribution(
    image_bytes: bytes,
    filename: Optional[str] = "upload.jpg",
    registry: Optional["ModelRegistry"] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    file_path: Optional[Path] = None,
    existing_analysis: Optional[Dict[str, Any]] = None,
    c2pa_result: Optional[Dict[str, Any]] = None,
    c2pa_reader_factory: Optional[Any] = None,
    include_gemini: bool = False,
    gemini_api_key: Optional[str] = None,
    gemini_client_factory: Optional[Any] = None,
    include_groq: Optional[bool] = None,
    groq_api_key: Optional[str] = None,
    groq_client_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute the full Image Attribution workflow with C2PA verification while preserving existing models."""
    start_time = time.perf_counter()
    resolved_id = analysis_id or uuid.uuid4().hex

    # 1. Reuse existing Phase 5 image analysis pipeline (validation + ML models + forensics)
    if existing_analysis is not None:
        base_analysis = existing_analysis
    else:
        container = _detect_container_format(image_bytes)
        if container == "UNKNOWN":
            from app.utils.file_validation import FileValidationError

            raise FileValidationError(
                "Invalid image file contents: file signature does not match JPEG, PNG, or WEBP."
            )
        from app.services.image_pipeline import analyze_image_bytes

        base_analysis = analyze_image_bytes(
            image_bytes=image_bytes,
            filename=filename,
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=resolved_id,
            include_gemini=False,
        )

    # 2. Extract deep metadata (EXIF, XMP, PNG chunks, WebP chunks, IPTC, C2PA markers)
    metadata = extract_image_metadata(
        image_bytes=image_bytes,
        filename=filename or (base_analysis.get("file_information") or {}).get("filename"),
        file_path=file_path,
    )
    searchable_fields: Dict[str, str] = dict(metadata.get("searchable_fields") or {})

    # 3. Verify C2PA Content Credentials & provenance
    resolved_c2pa = c2pa_result or verify_c2pa_credentials(
        raw_bytes=image_bytes,
        file_path=file_path,
        filename=filename or metadata.get("filename"),
        media_type="image",
        reader_factory=c2pa_reader_factory,
    )
    provenance_summary = analyze_provenance(metadata=metadata, c2pa_result=resolved_c2pa)

    # 4. Match documented signatures strictly against extracted metadata
    ai_matches = match_tool_signatures("image", searchable_fields, AI_GENERATION_TOOLS)
    editor_matches = match_tool_signatures("image", searchable_fields, EDITING_APPLICATIONS)
    digital_source_ai_uri = detect_digital_source_type_ai(searchable_fields)
    if not digital_source_ai_uri and resolved_c2pa.get("digital_source_type"):
        c2pa_dst = str(resolved_c2pa["digital_source_type"])
        if any(tok in c2pa_dst.lower() for tok in AI_DIGITAL_SOURCE_URIS):
            digital_source_ai_uri = c2pa_dst

    ai_detection = base_analysis.get("ai_detection") or {}
    manipulation_detection = base_analysis.get("manipulation_detection") or {}
    forensic_analysis = base_analysis.get("forensic_analysis") or {}

    classification_info = _derive_image_classification(
        ai_detection=ai_detection,
        manipulation_detection=manipulation_detection,
        forensic_analysis=forensic_analysis,
        digital_source_ai_uri=digital_source_ai_uri,
        ai_tool_matches=ai_matches,
    )

    ai_tool_attribution = _evaluate_ai_tool_attribution(
        metadata=metadata,
        classification_info=classification_info,
        ai_matches=ai_matches,
        digital_source_ai_uri=digital_source_ai_uri,
        c2pa_result=resolved_c2pa,
    )

    editing_app_attribution = _evaluate_editing_app_attribution(
        metadata=metadata,
        editor_matches=editor_matches,
        c2pa_result=resolved_c2pa,
    )

    # 5. Forensic findings summary list
    forensic_findings: List[str] = [
        f"EXIF metadata {'available' if metadata['exif_present'] else 'not found'}.",
        f"XMP metadata {'available' if metadata['xmp_present'] else 'not found'}.",
    ]
    if metadata["png_text_present"]:
        forensic_findings.append("Embedded PNG text/generation metadata chunks found.")
    forensic_findings.append(
        f"C2PA credentials status: {resolved_c2pa.get('status', 'NOT_FOUND')} — {resolved_c2pa.get('summary')}"
    )

    if ai_detection.get("status") == "completed":
        forensic_findings.append(
            f"AI detection model ({ai_detection.get('model', 'EfficientNet-B0')}) predicted "
            f"'{ai_detection.get('predicted_class')}' ({float(ai_detection.get('confidence') or 0.0):.1%})."
        )
    else:
        forensic_findings.append("AI detection model weights are not loaded.")

    if manipulation_detection.get("status") == "completed":
        forensic_findings.append(
            f"Manipulation detection model predicted '{manipulation_detection.get('predicted_class')}' "
            f"({float(manipulation_detection.get('confidence') or 0.0):.1%})."
        )
    else:
        forensic_findings.append("Manipulation detection model weights are not loaded.")

    ml_and_forensic_payload = {
        "ai_detection": ai_detection,
        "manipulation_detection": manipulation_detection,
        "forensic_analysis": forensic_analysis,
        "explainability": base_analysis.get("explainability"),
        "overall_assessment": base_analysis.get("overall_assessment"),
    }

    metadata_investigation_payload = {
        "exif_present": metadata["exif_present"],
        "exif_fields": metadata["exif_fields"],
        "gps_present": metadata["gps_present"],
        "xmp_present": metadata["xmp_present"],
        "xmp_summary": metadata["xmp_summary"],
        "png_text_present": metadata["png_text_present"],
        "png_text_chunks": metadata["png_text_chunks"],
        "jpeg_comments": metadata["jpeg_comments"],
        "iptc_present": metadata["iptc_present"],
        "digital_source_type": digital_source_ai_uri,
        "exiftool_used": metadata["exiftool_used"],
    }

    evidence_correlation = correlate_attribution_evidence(
        media_type="image",
        classification_info=classification_info,
        ai_tool_attribution=ai_tool_attribution,
        editing_app_attribution=editing_app_attribution,
        metadata=metadata,
        c2pa_verification=resolved_c2pa,
        provenance_analysis=provenance_summary,
        ml_and_forensic_analysis=ml_and_forensic_payload,
        forensic_findings=forensic_findings,
    )

    origin_summary = build_origin_attribution_summary(
        media_type="image",
        classification_info=classification_info,
        ai_tool_attribution=ai_tool_attribution,
        editing_app_attribution=editing_app_attribution,
        metadata=metadata,
        c2pa_verification=resolved_c2pa,
        provenance_analysis=provenance_summary,
        forensic_analysis=forensic_analysis,
        filename=filename or (base_analysis.get("file_information") or {}).get("filename"),
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    result = {
        "investigation_id": resolved_id,
        "media_type": "image",
        "status": "completed",
        "processing_time_ms": elapsed_ms,
        "file_information": base_analysis.get("file_information")
        or {
            "filename": metadata["filename"],
            "format": metadata["container_format"],
            "file_size_bytes": metadata["file_size_bytes"],
            "dimensions": metadata["dimensions"],
        },
        "sha256": metadata["sha256"],
        "media_classification": classification_info,
        "ai_generation_attribution": ai_tool_attribution,
        "editing_application_attribution": editing_app_attribution,
        "origin_summary": origin_summary,
        "metadata_investigation": metadata_investigation_payload,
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
