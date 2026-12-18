"""Phase 6: Evidence Correlation Engine for Media Origin & Tool Attribution.

Correlates ML model predictions, forensic findings, EXIF/XMP/PNG/ID3/RIFF/Vorbis/FFprobe
metadata, encoding details, C2PA Content Credentials, and provenance checks into separate,
evidence-backed summaries without altering original ML scores or fabricating attribution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_POSSIBLE_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
)


def _summarize_tool_confidence_basis(status: str, has_multiple_sources: bool) -> str:
    """Describe why an attribution status was assigned using strictly qualitative evidence tiers."""
    if status == ATTRIBUTION_STATUS_VERIFIED:
        return "Cryptographically signed C2PA Content Credentials corroborated the tool identity."
    if status == ATTRIBUTION_STATUS_METADATA_MATCH:
        if has_multiple_sources:
            return "Multiple self-declared metadata fields matched documented tool signatures (not cryptographically verified)."
        return "A documented metadata field matched tool signatures (self-declared; not cryptographically verified)."
    if status == ATTRIBUTION_STATUS_POSSIBLE_MATCH:
        return "Weak or indirect metadata indicators matched a candidate tool, insufficient for confirmation."
    return "Insufficient verified provenance or metadata signatures to identify a specific tool."


def correlate_attribution_evidence(
    *,
    media_type: str,
    classification_info: Dict[str, Any],
    ai_tool_attribution: Dict[str, Any],
    editing_app_attribution: Dict[str, Any],
    metadata: Dict[str, Any],
    c2pa_verification: Dict[str, Any],
    provenance_analysis: Dict[str, Any],
    ml_and_forensic_analysis: Dict[str, Any],
    forensic_findings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Correlate all extracted evidence into four strictly separated investigative assessments.

    Never averages or alters original ML model predictions, and never converts UNKNOWN tool
    attribution into a guessed generator or editor.
    """
    kind = media_type.strip().lower()
    cross_signal_notes: List[str] = []
    evidence_sources_present: List[str] = []

    # Inventory available evidence channels
    if c2pa_verification.get("verified"):
        evidence_sources_present.append("c2pa_verified")
    elif c2pa_verification.get("c2pa_present"):
        evidence_sources_present.append("c2pa_unverified_or_invalid")
    if metadata.get("exif_present"):
        evidence_sources_present.append("exif")
    if metadata.get("xmp_present"):
        evidence_sources_present.append("xmp")
    if metadata.get("png_text_present"):
        evidence_sources_present.append("png_text")
    if metadata.get("id3_present"):
        evidence_sources_present.append("id3")
    if metadata.get("container_tags_present"):
        evidence_sources_present.append("container_tags")
    if metadata.get("exiftool_used"):
        evidence_sources_present.append("exiftool")

    # Determine ML signal availability cleanly by media type (preserving raw predictions)
    ml_signals: Dict[str, Any] = {}
    ai_model_available = False
    manip_model_available = False

    if kind == "image":
        ai_det = ml_and_forensic_analysis.get("ai_detection") or {}
        man_det = ml_and_forensic_analysis.get("manipulation_detection") or {}
        forensic = ml_and_forensic_analysis.get("forensic_analysis") or {}
        ai_model_available = ai_det.get("status") == "completed"
        manip_model_available = man_det.get("status") == "completed"
        if ai_model_available:
            evidence_sources_present.append("ml_ai_detector")
        if manip_model_available:
            evidence_sources_present.append("ml_manipulation_detector")
        if forensic:
            evidence_sources_present.append("image_forensics")
        ml_signals = {
            "ai_detection_status": ai_det.get("status") or "unavailable",
            "ai_predicted_class": ai_det.get("predicted_class"),
            "ai_confidence": ai_det.get("confidence"),
            "manipulation_detection_status": man_det.get("status") or "unavailable",
            "manipulation_predicted_class": man_det.get("predicted_class"),
            "manipulation_confidence": man_det.get("confidence"),
            "ela_level": (forensic.get("ela") or {}).get("indicator_level"),
            "noise_level": (forensic.get("noise_analysis") or {}).get("indicator_level"),
        }
    elif kind == "video":
        frames = [
            f
            for f in (ml_and_forensic_analysis.get("frame_results") or [])
            if f.get("status") == "completed"
        ]
        ai_model_available = any(
            (f.get("ai_detection") or {}).get("status") == "completed" for f in frames
        )
        manip_model_available = any(
            (f.get("manipulation_detection") or {}).get("status") == "completed" for f in frames
        )
        if ai_model_available:
            evidence_sources_present.append("ml_video_frame_ai_detector")
        if manip_model_available:
            evidence_sources_present.append("ml_video_frame_manipulation_detector")
        if metadata.get("video_stream", {}).get("present"):
            evidence_sources_present.append("video_stream_headers")
        if metadata.get("audio_stream", {}).get("present"):
            evidence_sources_present.append("audio_stream_headers")
        ml_signals = {
            "frames_analyzed": classification_info.get("frames_analyzed", len(frames)),
            "ai_flagged_frames": classification_info.get("ai_flagged_frames", 0),
            "manipulation_flagged_frames": classification_info.get("manipulation_flagged_frames", 0),
            "ai_max_frame_confidence": classification_info.get("ai_max_frame_confidence"),
            "manipulation_max_frame_confidence": classification_info.get(
                "manipulation_max_frame_confidence"
            ),
            "ai_detection_status": "completed" if ai_model_available else "unavailable",
            "manipulation_detection_status": "completed" if manip_model_available else "unavailable",
        }
    elif kind == "audio":
        synth_det = ml_and_forensic_analysis.get("synthetic_audio_detection") or {}
        speech_det = ml_and_forensic_analysis.get("synthetic_speech_detection") or {}
        noise = ml_and_forensic_analysis.get("noise_analysis") or {}
        ai_model_available = (
            synth_det.get("status") == "completed" or speech_det.get("status") == "completed"
        )
        if synth_det.get("status") == "completed":
            evidence_sources_present.append("ml_synthetic_audio_detector")
        if speech_det.get("status") == "completed":
            evidence_sources_present.append("ml_synthetic_speech_detector")
        if noise or ml_and_forensic_analysis.get("spectral_features"):
            evidence_sources_present.append("audio_dsp_spectral_noise")
        ml_signals = {
            "synthetic_audio_status": synth_det.get("status") or "unavailable",
            "synthetic_audio_predicted_class": synth_det.get("predicted_class"),
            "synthetic_audio_confidence": synth_det.get("confidence"),
            "synthetic_speech_status": speech_det.get("status") or "unavailable",
            "synthetic_speech_predicted_class": speech_det.get("predicted_class"),
            "synthetic_speech_confidence": speech_det.get("confidence"),
            "noise_level": noise.get("indicator_level"),
            "elevated_segments_count": classification_info.get("elevated_segments_count", 0),
            "total_segments_count": classification_info.get("total_segments_count", 0),
        }

    # Cross-signal consistency & tampering checks
    is_ai = bool(classification_info.get("is_ai_generated"))
    is_manip = bool(classification_info.get("is_manipulated"))
    dst_uri = provenance_analysis.get("digital_source_type") or metadata.get("digital_source_type")

    if provenance_analysis.get("c2pa_tampered_or_invalid"):
        cross_signal_notes.append(
            "C2PA Content Credentials failed validation (hash mismatch or untrusted/tampered manifest); "
            "cryptographic tool claims were rejected."
        )
    elif c2pa_verification.get("c2pa_present") and not c2pa_verification.get("verified"):
        cross_signal_notes.append(
            "Embedded C2PA/JUMBF container markers exist, but cryptographic signature verification could not confirm them."
        )

    if is_ai and ai_tool_attribution.get("status") == ATTRIBUTION_STATUS_UNKNOWN:
        cross_signal_notes.append(
            "AI-generation signals were detected while platform attribution remains UNKNOWN; "
            "platform metadata or Content Credentials may have been stripped during export or re-sharing."
        )

    if is_ai and ai_model_available and (
        (kind == "image" and "real" in str(ml_signals.get("ai_predicted_class") or "").lower())
        or (
            kind == "video"
            and ml_signals.get("ai_flagged_frames", 0) == 0
            and (dst_uri or ai_tool_attribution.get("status") in (ATTRIBUTION_STATUS_VERIFIED, ATTRIBUTION_STATUS_METADATA_MATCH))
        )
    ):
        cross_signal_notes.append(
            "Metadata or C2PA provenance indicates algorithmic synthesis even though visual ML scores alone were below threshold."
        )

    if is_manip and editing_app_attribution.get("status") == ATTRIBUTION_STATUS_UNKNOWN:
        cross_signal_notes.append(
            "Manipulation indicators were flagged without identifying a specific editing application in metadata; "
            "pixel/frame anomalies alone do not reveal which editor was used."
        )

    if editing_app_attribution.get("status") in (
        ATTRIBUTION_STATUS_VERIFIED,
        ATTRIBUTION_STATUS_METADATA_MATCH,
    ) and not is_manip:
        cross_signal_notes.append(
            f"Metadata references {editing_app_attribution.get('application')}, while no strong tampering indicators were flagged "
            "(routine export or conversion history)."
        )

    # 1. AI Generation Assessment (separate section)
    ai_gen_evidence: List[str] = []
    if ai_model_available:
        ai_gen_evidence.append(classification_info.get("basis") or "ML AI detection completed.")
    else:
        ai_gen_evidence.append("No trained AI-detection ML predictions were available for this media type.")
    if dst_uri:
        ai_gen_evidence.append(f"IPTC/XMP DigitalSourceType URI present: {dst_uri}.")
    if provenance_analysis.get("c2pa_verified") and c2pa_verification.get("ai_generator"):
        ai_gen_evidence.append(f"Verified C2PA generator claim: {c2pa_verification['ai_generator']}.")

    ai_generation_assessment = {
        "detected": is_ai,
        "classification_label": (
            "AI-generated"
            if is_ai and not is_manip
            else ("AI-generated and manipulated" if is_ai and is_manip else "Not flagged as AI-generated")
        ),
        "ml_model_available": ai_model_available,
        "ml_signals": ml_signals,
        "supporting_evidence": ai_gen_evidence,
        "caveat": (
            "ML classification scores are investigative indicators preserved without modification and may "
            "be affected by compression or re-encoding."
        ),
    }

    # 2. Media Manipulation Assessment (separate section)
    manip_evidence: List[str] = []
    if manip_model_available:
        manip_evidence.append(classification_info.get("basis") or "ML manipulation detection completed.")
    elif kind == "image" and ml_signals.get("ela_level"):
        manip_evidence.append(
            f"Forensic ELA level={ml_signals.get('ela_level')}, noise level={ml_signals.get('noise_level')}."
        )
    elif kind == "audio":
        manip_evidence.append(
            f"{ml_signals.get('elevated_segments_count', 0)} of {ml_signals.get('total_segments_count', 0)} "
            f"segments flagged elevated; acoustic noise level={ml_signals.get('noise_level') or 'unknown'}."
        )
    else:
        manip_evidence.append("No trained manipulation-specific classifier predictions were produced.")

    if provenance_analysis.get("c2pa_tampered_or_invalid"):
        manip_evidence.append("Invalid/mismatched C2PA credentials suggest post-signing modification.")

    media_manipulation_assessment = {
        "detected": is_manip,
        "ml_model_available": manip_model_available,
        "c2pa_integrity_warning": bool(provenance_analysis.get("c2pa_tampered_or_invalid")),
        "supporting_evidence": manip_evidence,
        "caveat": (
            "Re-saving, platform compression, or color correction can produce forensic or metadata "
            "changes without deceptive intent."
        ),
    }

    # 3. Generation Tool Attribution Assessment (separate section)
    ai_status = str(ai_tool_attribution.get("status") or ATTRIBUTION_STATUS_UNKNOWN)
    ai_candidates = ai_tool_attribution.get("candidates") or []
    ai_multi_source = len(ai_candidates) > 1 or bool(
        ai_candidates and len(ai_candidates[0].get("matched_fields") or []) > 1
    )
    generation_tool_assessment = {
        "tool": ai_tool_attribution.get("tool") or "Unknown",
        "status": ai_status,
        "verified": ai_status == ATTRIBUTION_STATUS_VERIFIED,
        "confidence_basis": _summarize_tool_confidence_basis(ai_status, ai_multi_source),
        "evidence": ai_tool_attribution.get("evidence") or [],
        "candidates": ai_candidates,
        "summary": ai_tool_attribution.get("summary") or "",
    }

    # 4. Editing Application Attribution Assessment (separate section)
    ed_status = str(editing_app_attribution.get("status") or ATTRIBUTION_STATUS_UNKNOWN)
    ed_candidates = editing_app_attribution.get("candidates") or []
    ed_multi_source = len(ed_candidates) > 1 or bool(
        ed_candidates and len(ed_candidates[0].get("matched_fields") or []) > 1
    )
    editing_application_assessment = {
        "application": editing_app_attribution.get("application") or "Unknown",
        "status": ed_status,
        "verified": ed_status == ATTRIBUTION_STATUS_VERIFIED,
        "confidence_basis": _summarize_tool_confidence_basis(ed_status, ed_multi_source),
        "evidence": editing_app_attribution.get("evidence") or [],
        "candidates": ed_candidates,
        "summary": editing_app_attribution.get("summary") or "",
        "caveat": editing_app_attribution.get("caveat") or "",
    }

    return {
        "media_type": kind,
        "evidence_sources_present": evidence_sources_present,
        "overall_media_classification": classification_info.get("classification"),
        "ai_generation_assessment": ai_generation_assessment,
        "media_manipulation_assessment": media_manipulation_assessment,
        "generation_tool_attribution": generation_tool_assessment,
        "editing_application_attribution": editing_application_assessment,
        "cross_signal_notes": cross_signal_notes,
        "forensic_findings_snapshot": list(forensic_findings or []),
    }
