"""Phase 5: Audio Origin & Tool Attribution Engine.

Supports MP3, WAV, FLAC, M4A, AAC, and OGG formats. Extracts ID3v1/v2, RIFF INFO/bext,
Vorbis/FLAC/OGG comments, FFprobe encoding/stream metadata, embedded XMP, and C2PA
Content Credentials, while reusing existing Phase 7 audio/speech analysis pipelines
without fabricating ML predictions when model checkpoints are unavailable.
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
from app.attribution.metadata_extractor import extract_audio_metadata_attribution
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

SYNTHETIC_AUDIO_KEYWORDS = ("ai", "fake", "synthetic", "cloned", "spoof", "generated", "tts")


class AudioAttributionValidationError(ValueError):
    """Raised when an uploaded audio file fails format, size, or container validation."""


def _is_synthetic_audio_class(predicted_class: Any) -> bool:
    if not predicted_class:
        return False
    lowered = str(predicted_class).strip().lower()
    if any(neg in lowered for neg in ("real", "human", "bonafide", "authentic", "genuine")):
        return False
    return any(kw in lowered for kw in SYNTHETIC_AUDIO_KEYWORDS)


def _validate_audio_for_attribution(
    audio_path: Path,
    original_filename: Optional[str] = None,
) -> Dict[str, Any]:
    if not audio_path.is_file():
        raise AudioAttributionValidationError("Audio file does not exist.")
    size = audio_path.stat().st_size
    if size <= 0:
        raise AudioAttributionValidationError("Uploaded audio file is empty.")
    if size > settings.max_audio_size_bytes:
        max_mb = settings.max_audio_size_bytes / (1024 * 1024)
        raise AudioAttributionValidationError(
            f"Audio exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    safe_name = sanitize_filename(original_filename or audio_path.name, fallback="audio.wav")
    ext = Path(safe_name).suffix.lower() or audio_path.suffix.lower()
    if ext not in settings.allowed_attribution_audio_extensions:
        raise AudioAttributionValidationError(
            f"Unsupported audio format '{ext or 'none'}'. Allowed: {', '.join(settings.allowed_attribution_audio_extensions)}."
        )
    return {"filename": safe_name, "extension": ext, "file_size_bytes": size}


def _run_existing_audio_pipeline(
    audio_path: Path,
    original_filename: str,
    ext: str,
    file_size_bytes: int,
    registry: Optional["ModelRegistry"],
    artifact_dir: Optional[Path],
    analysis_id: str,
    segment_seconds: Optional[float],
    metadata_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Reuse Phase 7 `analyze_audio_file` for standard formats or compatible `.aac` decoding."""
    if ext in settings.allowed_audio_extensions:
        from app.audio_analysis.audio_pipeline import analyze_audio_file

        return analyze_audio_file(
            audio_path=audio_path,
            original_filename=original_filename,
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=analysis_id,
            segment_seconds=segment_seconds,
            include_gemini=False,
        )

    # .aac attribution support: decode with FFmpeg + reuse existing detectors & DSP helpers cleanly
    try:
        from app.audio_analysis.audio_pipeline import aggregate_audio_evidence
        from app.audio_analysis.features import (
            analyze_audio_noise,
            compute_waveform_points,
            extract_spectral_and_mfcc,
            segment_audio_timeline,
        )
        from app.audio_analysis.metadata import _decode_audio_ffmpeg
        from app.services.model_registry import get_model_registry

        resolved_registry = registry or get_model_registry()
        if resolved_registry.audio_detector.status == "uninitialized":
            resolved_registry.load_all()

        target_sr = settings.audio_analysis_sample_rate
        samples = _decode_audio_ffmpeg(audio_path, target_sr)
        waveform_points = compute_waveform_points(samples, target_sr)
        spectral_bundle = extract_spectral_and_mfcc(samples, sample_rate=target_sr)
        noise_analysis = analyze_audio_noise(samples, target_sr)
        seg_sec = float(segment_seconds or settings.audio_segment_seconds)
        segments = segment_audio_timeline(
            samples=samples,
            sample_rate=target_sr,
            spectral_arrays=spectral_bundle["arrays"],
            segment_seconds=seg_sec,
        )
        synthetic_detection = resolved_registry.audio_detector.predict(samples, target_sr)
        speech_detection = resolved_registry.speech_detector.predict(samples, target_sr)
        aggregation = aggregate_audio_evidence(
            spectral_features=spectral_bundle["summary"],
            noise_analysis=noise_analysis,
            segments=segments,
            synthetic_detection=synthetic_detection,
            speech_detection=speech_detection,
        )
        astream = metadata_snapshot.get("audio_stream") or {}
        return {
            "analysis_id": analysis_id,
            "media_type": "audio",
            "status": "completed",
            "audio_metadata": {
                "filename": original_filename,
                "audio_format": ext.lstrip(".").upper(),
                "duration_seconds": metadata_snapshot.get("duration_seconds")
                or round(float(samples.size) / float(target_sr), 3),
                "sample_rate": int(astream.get("sample_rate") or target_sr),
                "channels": int(astream.get("channels") or 1),
                "codec": astream.get("codec") or "aac",
                "bitrate_bps": metadata_snapshot.get("bit_rate"),
                "file_size_bytes": file_size_bytes,
                "analysis_sample_rate": target_sr,
                "total_samples": int(samples.size),
            },
            "waveform_points": waveform_points,
            "spectral_features": spectral_bundle["summary"],
            "noise_analysis": noise_analysis,
            "segments": segments,
            "synthetic_audio_detection": synthetic_detection,
            "synthetic_speech_detection": speech_detection,
            "visualizations": {},
            "overall_assessment": {
                "label": aggregation["label"],
                "explanation": aggregation["explanation"],
                "suspicious_indicator_present": aggregation["suspicious_indicator_present"],
                "supporting_findings": aggregation["supporting_findings"],
            },
            "limitations": aggregation["limitations"],
        }
    except Exception as exc:
        logger.info("AAC DSP decoding skipped/unavailable (%s); continuing metadata/provenance attribution.", exc)
        return {
            "analysis_id": analysis_id,
            "media_type": "audio",
            "status": "metadata_only",
            "audio_metadata": {
                "filename": original_filename,
                "audio_format": ext.lstrip(".").upper(),
                "file_size_bytes": file_size_bytes,
            },
            "synthetic_audio_detection": {
                "status": "unavailable",
                "predicted_class": None,
                "confidence": None,
                "reason": "Trained audio detector weights are not loaded or AAC decoder unavailable.",
            },
            "synthetic_speech_detection": {
                "status": "unavailable",
                "predicted_class": None,
                "confidence": None,
                "reason": "Trained speech detector weights are not loaded or AAC decoder unavailable.",
            },
            "noise_analysis": {},
            "segments": [],
            "spectral_features": {},
            "overall_assessment": {
                "label": "Metadata & provenance inspected (audio ML model unavailable)",
                "explanation": "Metadata, ID3/container tags, and C2PA credentials were inspected.",
                "suspicious_indicator_present": False,
                "supporting_findings": [],
            },
            "limitations": [
                "No trained synthetic-audio model prediction was available for this audio file; ML scores were not fabricated."
            ],
        }


def _derive_audio_classification(
    base_analysis: Dict[str, Any],
    digital_source_ai_uri: Optional[str],
    ai_matches: List[SignatureMatch],
) -> Dict[str, Any]:
    """Summarize existing audio/speech ML outputs and DSP indicators honestly without inventing scores."""
    synth_det = base_analysis.get("synthetic_audio_detection") or {}
    speech_det = base_analysis.get("synthetic_speech_detection") or {}

    audio_done = synth_det.get("status") == "completed"
    speech_done = speech_det.get("status") == "completed"
    any_ml_done = audio_done or speech_done

    audio_conf = float(synth_det.get("confidence") or 0.0) if audio_done else None
    speech_conf = float(speech_det.get("confidence") or 0.0) if speech_done else None

    audio_flag = bool(
        audio_done
        and _is_synthetic_audio_class(synth_det.get("predicted_class"))
        and (audio_conf or 0.0) >= 0.5
    )
    speech_flag = bool(
        speech_done
        and _is_synthetic_audio_class(speech_det.get("predicted_class"))
        and (speech_conf or 0.0) >= 0.5
    )
    is_ai = audio_flag or speech_flag

    if not any_ml_done and digital_source_ai_uri:
        is_ai = True
    if not any_ml_done and any(
        m.match_strength in (ATTRIBUTION_STATUS_VERIFIED, ATTRIBUTION_STATUS_METADATA_MATCH)
        for m in ai_matches
    ):
        is_ai = True

    segments = base_analysis.get("segments") or []
    elevated_segments = [s for s in segments if str(s.get("indicator") or "").lower() == "elevated"]
    noise = base_analysis.get("noise_analysis") or {}
    noise_level = str(noise.get("indicator_level") or "").lower()
    # Audio manipulation / splicing indicator requires multiple elevated acoustic segment shifts or noise anomalies
    is_manip = len(elevated_segments) >= 2 and noise_level == "elevated"

    if is_ai and is_manip:
        classification = "AI-generated and manipulated"
    elif is_ai:
        classification = "AI-generated"
    elif is_manip:
        classification = "Manipulated"
    else:
        classification = "Real / Human-created"

    basis_parts: List[str] = []
    if audio_done:
        basis_parts.append(
            f"Synthetic audio classifier predicted '{synth_det.get('predicted_class')}' ({audio_conf:.1%})."
        )
    else:
        basis_parts.append(
            f"Synthetic audio classifier unavailable ({synth_det.get('reason') or synth_det.get('status') or 'weights missing'})."
        )

    if speech_done:
        basis_parts.append(
            f"Synthetic speech classifier predicted '{speech_det.get('predicted_class')}' ({speech_conf:.1%})."
        )
    else:
        basis_parts.append(
            f"Synthetic speech classifier unavailable ({speech_det.get('reason') or speech_det.get('status') or 'weights missing'})."
        )

    if elevated_segments:
        basis_parts.append(
            f"{len(elevated_segments)} of {len(segments)} audio segment(s) showed elevated spectral/energy shifts."
        )
    if digital_source_ai_uri:
        basis_parts.append(f"Container/XMP DigitalSourceType indicates algorithmic media ({digital_source_ai_uri}).")

    proposed_module_note = None
    if not any_ml_done:
        proposed_module_note = (
            "No trained audio/speech model weights are currently loaded. Existing compatible Keras "
            "integration modules (`AudioSyntheticDetector` in `trained_models/audio_detector/` and "
            "`SpeechSyntheticDetector` in `trained_models/speech_detector/`) are ready whenever trained "
            "checkpoints are added."
        )

    return {
        "classification": classification,
        "is_ai_generated": is_ai,
        "is_manipulated": is_manip,
        "ml_model_available": any_ml_done,
        "synthetic_audio_prediction": synth_det.get("predicted_class") if audio_done else None,
        "synthetic_audio_confidence": synth_det.get("confidence") if audio_done else None,
        "synthetic_speech_prediction": speech_det.get("predicted_class") if speech_done else None,
        "synthetic_speech_confidence": speech_det.get("confidence") if speech_done else None,
        "elevated_segments_count": len(elevated_segments),
        "total_segments_count": len(segments),
        "basis": " ".join(basis_parts),
        "proposed_audio_model_module": proposed_module_note,
    }


def analyze_audio_attribution(
    audio_path: Path,
    original_filename: Optional[str] = None,
    registry: Optional["ModelRegistry"] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    segment_seconds: Optional[float] = None,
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
    """Execute full Phase 5 Audio Attribution workflow without fabricating models or tools."""
    start_time = time.perf_counter()
    resolved_id = analysis_id or uuid.uuid4().hex

    ainfo = _validate_audio_for_attribution(audio_path, original_filename=original_filename)
    safe_name = ainfo["filename"]
    ext = ainfo["extension"]

    # 1. Extract ID3, RIFF, Vorbis/FLAC/OGG, FFprobe stream, XMP, and SHA-256 metadata
    metadata = extract_audio_metadata_attribution(
        audio_path=audio_path,
        original_filename=safe_name,
        ffprobe_output=ffprobe_output,
    )
    searchable_fields: Dict[str, str] = dict(metadata.get("searchable_fields") or {})

    # 2. Verify C2PA Content Credentials & provenance
    resolved_c2pa = c2pa_result or verify_c2pa_credentials(
        file_path=audio_path,
        filename=safe_name,
        media_type="audio",
        reader_factory=c2pa_reader_factory,
    )
    provenance_summary = analyze_provenance(metadata=metadata, c2pa_result=resolved_c2pa)

    # 3. Execute existing Phase 7 audio pipeline if available (or reuse supplied result)
    if existing_analysis is not None:
        base_analysis = existing_analysis
    else:
        base_analysis = _run_existing_audio_pipeline(
            audio_path=audio_path,
            original_filename=safe_name,
            ext=ext,
            file_size_bytes=ainfo["file_size_bytes"],
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=resolved_id,
            segment_seconds=segment_seconds,
            metadata_snapshot=metadata,
        )

    # 4. Match documented audio AI generation platforms and audio editing applications
    ai_matches = match_tool_signatures("audio", searchable_fields, AI_GENERATION_TOOLS)
    editor_matches = match_tool_signatures("audio", searchable_fields, EDITING_APPLICATIONS)
    digital_source_ai_uri = detect_digital_source_type_ai(searchable_fields)
    if not digital_source_ai_uri and resolved_c2pa.get("digital_source_type"):
        c2pa_dst = str(resolved_c2pa["digital_source_type"])
        if any(tok in c2pa_dst.lower() for tok in AI_DIGITAL_SOURCE_URIS):
            digital_source_ai_uri = c2pa_dst

    classification_info = _derive_audio_classification(
        base_analysis=base_analysis,
        digital_source_ai_uri=digital_source_ai_uri,
        ai_matches=ai_matches,
    )

    # AI audio generation tool attribution
    if resolved_c2pa.get("verified") and resolved_c2pa.get("ai_generator"):
        ai_tool_attr = {
            "tool": resolved_c2pa["ai_generator"],
            "status": ATTRIBUTION_STATUS_VERIFIED,
            "evidence": [resolved_c2pa.get("summary") or "Verified C2PA audio generator claim."],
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
            "summary": (
                f"ID3, container, or XMP metadata indicates {primary.tool_name} "
                "(not cryptographically verified)."
            ),
        }
    elif resolved_c2pa.get("status") == "UNVERIFIED_MANIFEST" and resolved_c2pa.get("unverified_ai_generator_claim"):
        claimed_tool = str(resolved_c2pa["unverified_ai_generator_claim"])
        ai_tool_attr = {
            "tool": claimed_tool,
            "status": ATTRIBUTION_STATUS_METADATA_MATCH,
            "evidence": [f"Embedded C2PA/JUMBF container bytes name '{claimed_tool}'."],
            "candidates": [m.to_dict() for m in ai_matches],
            "summary": f"Embedded C2PA container bytes indicate {claimed_tool} (not cryptographically verified).",
        }
    elif classification_info["is_ai_generated"]:
        ai_tool_attr = {
            "tool": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [
                "No ElevenLabs, OpenAI Audio, Google AI Audio, Suno, or Udio metadata or verified C2PA claim was found."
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

    # Audio editing application attribution
    if resolved_c2pa.get("verified") and resolved_c2pa.get("editing_application"):
        editor_attr = {
            "application": resolved_c2pa["editing_application"],
            "status": ATTRIBUTION_STATUS_VERIFIED,
            "evidence": [resolved_c2pa.get("summary") or "Verified C2PA audio editing claim."],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": f"Verified provenance records {resolved_c2pa['editing_application']}.",
            "caveat": "Verified provenance confirms the recorded software claim without proving malicious edits.",
        }
    elif editor_matches:
        primary_ed = editor_matches[0]
        editor_attr = {
            "application": primary_ed.tool_name,
            "status": primary_ed.match_strength,
            "evidence": [f"{m.reason} ({', '.join(m.matched_values[:2])})" for m in editor_matches],
            "candidates": [m.to_dict() for m in editor_matches],
            "summary": f"{primary_ed.tool_name}-related metadata was found in audio tags or XMP.",
            "caveat": (
                f"Presence of {primary_ed.tool_name} metadata indicates encoding or export history "
                "and does not independently prove malicious tampering."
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
            "caveat": f"Presence of unverified {claimed_ed} metadata indicates export history without proving tampering.",
        }
    else:
        editor_attr = {
            "application": "Unknown",
            "status": ATTRIBUTION_STATUS_UNKNOWN,
            "evidence": [
                "No audio editing application signature (Audacity, Adobe Audition, FL Studio, GarageBand, Ableton Live) was found."
            ],
            "candidates": [],
            "summary": MSG_EDITOR_UNKNOWN,
            "caveat": "Acoustic noise or splicing indicators cannot identify a specific audio editor without metadata.",
        }

    astream = metadata["audio_stream"]
    forensic_findings: List[str] = [
        f"Container format: {metadata['container_format']}; encoding codec={astream.get('codec') or 'unknown'}, sample_rate={astream.get('sample_rate') or '?'} Hz, channels={astream.get('channels') or '?'}.",
        f"ID3 tags {'found' if metadata['id3_present'] else 'not found'}; container/RIFF/Vorbis tags {'found' if metadata['container_tags_present'] else 'not found'}.",
        f"XMP metadata {'available' if metadata['xmp_present'] else 'not found'}.",
        f"C2PA credentials status: {resolved_c2pa.get('status', 'NOT_FOUND')}.",
        classification_info["basis"],
    ]
    if classification_info.get("proposed_audio_model_module"):
        forensic_findings.append(classification_info["proposed_audio_model_module"])

    ml_and_forensic_payload = {
        "synthetic_audio_detection": base_analysis.get("synthetic_audio_detection"),
        "synthetic_speech_detection": base_analysis.get("synthetic_speech_detection"),
        "spectral_features": base_analysis.get("spectral_features"),
        "noise_analysis": base_analysis.get("noise_analysis"),
        "segments": base_analysis.get("segments") or [],
        "waveform_points": base_analysis.get("waveform_points"),
        "visualizations": base_analysis.get("visualizations"),
        "overall_assessment": base_analysis.get("overall_assessment"),
        "limitations": base_analysis.get("limitations") or [],
    }
    metadata_for_correlation = dict(metadata)
    metadata_for_correlation["digital_source_type"] = digital_source_ai_uri

    evidence_correlation = correlate_attribution_evidence(
        media_type="audio",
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
        media_type="audio",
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
        "media_type": "audio",
        "status": "completed",
        "processing_time_ms": elapsed_ms,
        "file_information": base_analysis.get("audio_metadata")
        or {
            "filename": safe_name,
            "audio_format": metadata["container_format"],
            "file_size_bytes": ainfo["file_size_bytes"],
            "codec": astream.get("codec"),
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
            "id3_present": metadata["id3_present"],
            "id3_tags": metadata["id3_tags"],
            "riff_tags": metadata["riff_tags"],
            "vorbis_tags": metadata["vorbis_tags"],
            "mutagen_tags": metadata["mutagen_tags"],
            "xmp_present": metadata["xmp_present"],
            "xmp_summary": metadata["xmp_summary"],
            "audio_stream": astream,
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
