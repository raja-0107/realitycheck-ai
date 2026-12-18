"""Unified Audio Analysis Pipeline producing metadata, DSP features, visuals, segments, and assessment."""

from __future__ import annotations

import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from app.services.model_registry import ModelRegistry

from app.audio_analysis.features import (
    analyze_audio_noise,
    compute_waveform_points,
    extract_spectral_and_mfcc,
    segment_audio_timeline,
)
from app.audio_analysis.metadata import AudioMetadata, validate_and_decode_audio
from app.audio_analysis.visualizations import (
    save_mel_spectrogram_png,
    save_mfcc_png,
    save_spectrogram_png,
    save_waveform_png,
)
from app.core.config import settings

SYNTHETIC_AUDIO_KEYWORDS = ("ai", "fake", "synthetic", "cloned", "spoof", "generated", "tts")


def _is_synthetic_label(predicted_class: Any) -> bool:
    if not predicted_class:
        return False
    lowered = str(predicted_class).strip().lower()
    if any(neg in lowered for neg in ("real", "human", "bonafide", "authentic", "genuine")):
        return False
    return any(kw in lowered for kw in SYNTHETIC_AUDIO_KEYWORDS)


def aggregate_audio_evidence(
    spectral_features: Dict[str, Any],
    noise_analysis: Dict[str, Any],
    segments: List[Dict[str, Any]],
    synthetic_detection: Dict[str, Any],
    speech_detection: Optional[Dict[str, Any]] = None,
    confidence_threshold: float = 0.60,
) -> Dict[str, Any]:
    """Aggregate DSP, noise, segment, and optional Keras audio & speech classification outputs honestly."""
    findings: List[Dict[str, Any]] = []
    limitations: List[str] = []

    ml_available = synthetic_detection.get("status") == "completed"
    speech_available = bool(speech_detection and speech_detection.get("status") == "completed")
    any_ml_available = ml_available or speech_available
    ml_suspicious = False
    ml_borderline = False

    def _collect_classifier_finding(det_result: Dict[str, Any], category: str, default_name: str) -> None:
        nonlocal ml_suspicious, ml_borderline
        pred = det_result.get("predicted_class")
        conf = det_result.get("confidence") or 0.0
        if _is_synthetic_label(pred):
            if conf >= confidence_threshold:
                ml_suspicious = True
                findings.append(
                    {
                        "source": det_result.get("model", default_name),
                        "category": category,
                        "level": "suspicious",
                        "summary": f"Predicted '{pred}' with confidence {conf:.1%}.",
                    }
                )
            else:
                ml_borderline = True
                findings.append(
                    {
                        "source": det_result.get("model", default_name),
                        "category": category,
                        "level": "borderline",
                        "summary": f"Low-confidence prediction '{pred}' ({conf:.1%}); treated as inconclusive.",
                    }
                )
        else:
            findings.append(
                {
                    "source": det_result.get("model", default_name),
                    "category": category,
                    "level": "nominal",
                    "summary": f"Predicted '{pred}' ({conf:.1%}).",
                }
            )

    if ml_available:
        _collect_classifier_finding(synthetic_detection, "synthetic_audio_detection", "Synthetic Audio Detector")
    else:
        limitations.append(
            f"Synthetic audio classifier unavailable ({synthetic_detection.get('reason') or synthetic_detection.get('status')})."
        )

    if speech_available and speech_detection is not None:
        _collect_classifier_finding(speech_detection, "synthetic_speech_detection", "Synthetic Speech Detector")
    elif speech_detection is not None and speech_detection.get("status") != "unavailable":
        limitations.append(
            f"Synthetic speech classifier unavailable ({speech_detection.get('reason') or speech_detection.get('status')})."
        )

    noise_level = noise_analysis.get("indicator_level", "low")
    findings.append(
        {
            "source": "Audio Noise & Signal Quality",
            "category": "noise_analysis",
            "level": noise_level,
            "summary": (
                f"Noise floor {noise_analysis.get('noise_floor_dbfs')} dBFS, "
                f"estimated SNR {noise_analysis.get('snr_estimate_db')} dB, "
                f"clipping {noise_analysis.get('clipping_ratio'):.2%}."
            ),
        }
    )

    flat_mean = (spectral_features.get("spectral_flatness") or {}).get("mean", 0.0)
    centroid_mean = (spectral_features.get("spectral_centroid_hz") or {}).get("mean", 0.0)
    findings.append(
        {
            "source": "Spectral & MFCC Analysis",
            "category": "spectral_analysis",
            "level": "informational",
            "summary": (
                f"Mean spectral centroid {centroid_mean:.1f} Hz, "
                f"mean spectral flatness {flat_mean:.4f}, "
                f"{spectral_features.get('n_mfcc', 13)} MFCC bands extracted."
            ),
        }
    )

    elevated_segments = [s for s in segments if s.get("indicator") == "elevated"]
    if elevated_segments:
        findings.append(
            {
                "source": "Segment Transition Analysis",
                "category": "segmentation",
                "level": "moderate" if len(elevated_segments) == 1 else "elevated",
                "summary": (
                    f"{len(elevated_segments)} of {len(segments)} timestamped segments showed abrupt spectral or energy shifts."
                ),
            }
        )

    limitations.extend(
        [
            "Spectral, MFCC, and noise metrics describe acoustic signal properties and cannot alone establish deepfake synthesis or authenticity.",
            "Audio codecs, noise suppression, and microphone characteristics can substantially alter spectral rolloff and noise floor measurements.",
        ]
    )

    has_elevated_dsp = noise_level == "elevated" or len(elevated_segments) >= 2

    if not any_ml_available:
        label = "Acoustic profile analyzed (synthetic speech model unavailable)"
        explanation = (
            "Audio metadata, waveform, spectrograms, MFCCs, noise metrics, and timestamped segments were computed. "
            "Trained synthetic-audio classification weights are not currently loaded."
        )
    elif ml_suspicious and has_elevated_dsp:
        label = "Multiple suspicious audio indicators detected"
        explanation = (
            "The trained audio/speech detector flagged synthetic voice characteristics alongside elevated acoustic/segment anomalies."
        )
    elif ml_suspicious:
        label = "Potentially synthetic audio characteristics detected"
        explanation = (
            "The trained audio or speech detector identified patterns associated with synthetic or AI-generated speech; verify against spectral evidence."
        )
    elif ml_borderline or has_elevated_dsp:
        label = "Inconclusive"
        explanation = (
            "Borderline model confidence or isolated segment/noise anomalies were detected without multi-source confirmation."
        )
    else:
        label = "No strong suspicious audio indicators detected"
        explanation = (
            "Loaded audio/speech classification and acoustic checks did not flag strong synthetic or splicing indicators; this is not proof of authenticity."
        )

    return {
        "label": label,
        "explanation": explanation,
        "suspicious_indicator_present": bool(ml_suspicious or has_elevated_dsp),
        "supporting_findings": findings,
        "limitations": limitations,
    }


def analyze_audio_file(
    audio_path: Path,
    original_filename: Optional[str] = None,
    registry: Optional[ModelRegistry] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    segment_seconds: Optional[float] = None,
    include_gemini: bool = False,
) -> Dict[str, Any]:
    """Run complete audio analysis pipeline on an existing validated file path."""
    start_time = time.perf_counter()
    resolved_id = analysis_id or uuid.uuid4().hex
    if registry is None:
        from app.services.model_registry import get_model_registry

        resolved_registry = get_model_registry()
    else:
        resolved_registry = registry

    if resolved_registry.audio_detector.status == "uninitialized":
        resolved_registry.load_all()

    metadata: AudioMetadata
    metadata, samples = validate_and_decode_audio(
        audio_path=audio_path,
        original_filename=original_filename,
        target_sample_rate=settings.audio_analysis_sample_rate,
    )

    waveform_points = compute_waveform_points(samples, metadata.analysis_sample_rate)
    spectral_bundle = extract_spectral_and_mfcc(
        samples, sample_rate=metadata.analysis_sample_rate
    )
    spectral_summary = spectral_bundle["summary"]
    spectral_arrays = spectral_bundle["arrays"]

    noise_analysis = analyze_audio_noise(samples, metadata.analysis_sample_rate)

    seg_sec = float(segment_seconds or settings.audio_segment_seconds)
    segments = segment_audio_timeline(
        samples=samples,
        sample_rate=metadata.analysis_sample_rate,
        spectral_arrays=spectral_arrays,
        segment_seconds=seg_sec,
    )

    synthetic_detection = resolved_registry.audio_detector.predict(
        samples, metadata.analysis_sample_rate
    )
    speech_detection = resolved_registry.speech_detector.predict(
        samples, metadata.analysis_sample_rate
    )

    visualizations: Dict[str, Optional[str]] = {
        "waveform_path": None,
        "spectrogram_path": None,
        "mel_spectrogram_path": None,
        "mfcc_path": None,
    }
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        visualizations["waveform_path"] = save_waveform_png(
            samples, metadata.analysis_sample_rate, artifact_dir / "waveform.png"
        )
        visualizations["spectrogram_path"] = save_spectrogram_png(
            spectral_arrays["stft_db"],
            spectral_arrays["times"],
            spectral_arrays["freqs"],
            artifact_dir / "spectrogram.png",
        )
        visualizations["mel_spectrogram_path"] = save_mel_spectrogram_png(
            spectral_arrays["mel_db"],
            spectral_arrays["times"],
            metadata.analysis_sample_rate,
            artifact_dir / "mel_spectrogram.png",
        )
        visualizations["mfcc_path"] = save_mfcc_png(
            spectral_arrays["mfcc"],
            spectral_arrays["times"],
            artifact_dir / "mfcc.png",
        )

    aggregation = aggregate_audio_evidence(
        spectral_features=spectral_summary,
        noise_analysis=noise_analysis,
        segments=segments,
        synthetic_detection=synthetic_detection,
        speech_detection=speech_detection,
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    result: Dict[str, Any] = {
        "analysis_id": resolved_id,
        "media_type": "audio",
        "status": "completed",
        "processing_time_ms": elapsed_ms,
        "file_information": {
            "filename": metadata.filename,
            "format": metadata.audio_format,
            "file_size_bytes": metadata.file_size_bytes,
        },
        "audio_metadata": metadata.to_dict(),
        "waveform_points": waveform_points,
        "spectral_features": spectral_summary,
        "noise_analysis": noise_analysis,
        "segments": segments,
        "synthetic_audio_detection": synthetic_detection,
        "synthetic_speech_detection": speech_detection,
        "visualizations": visualizations,
        "overall_assessment": {
            "label": aggregation["label"],
            "explanation": aggregation["explanation"],
            "suspicious_indicator_present": aggregation["suspicious_indicator_present"],
            "supporting_findings": aggregation["supporting_findings"],
        },
        "limitations": aggregation["limitations"],
    }
    result["origin_attribution"] = _compute_audio_origin_attribution(
        audio_path=audio_path,
        filename=metadata.filename,
        analysis_result=result,
    )
    if include_gemini:
        from app.services.groq_explainer import explain_analysis_with_groq

        groq_out = explain_analysis_with_groq(result)
        result["groq_explanation"] = groq_out
        result["gemini_explanation"] = groq_out
    return result


def _compute_audio_origin_attribution(
    audio_path: Path,
    filename: str,
    analysis_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine ID3/RIFF/Vorbis/FFprobe tags, C2PA, filename hints, and acoustic ML signals."""
    from app.attribution.audio_attribution import _derive_audio_classification
    from app.attribution.c2pa_verifier import verify_c2pa_credentials
    from app.attribution.metadata_extractor import extract_audio_metadata_attribution
    from app.attribution.origin_predictor import build_origin_attribution_summary
    from app.attribution.provenance_analyzer import analyze_provenance
    from app.attribution.tool_database import (
        AI_DIGITAL_SOURCE_URIS,
        AI_GENERATION_TOOLS,
        ATTRIBUTION_STATUS_VERIFIED,
        EDITING_APPLICATIONS,
        detect_digital_source_type_ai,
        match_tool_signatures,
    )

    try:
        metadata = extract_audio_metadata_attribution(
            audio_path=audio_path,
            original_filename=filename,
        )
        searchable_fields = dict(metadata.get("searchable_fields") or {})
        c2pa_res = verify_c2pa_credentials(
            file_path=audio_path,
            filename=filename,
            media_type="audio",
        )
        provenance_summary = analyze_provenance(metadata=metadata, c2pa_result=c2pa_res)
        ai_matches = match_tool_signatures("audio", searchable_fields, AI_GENERATION_TOOLS)
        editor_matches = match_tool_signatures("audio", searchable_fields, EDITING_APPLICATIONS)
        digital_source_ai_uri = detect_digital_source_type_ai(searchable_fields)
        if not digital_source_ai_uri and c2pa_res.get("digital_source_type"):
            c2pa_dst = str(c2pa_res["digital_source_type"])
            if any(tok in c2pa_dst.lower() for tok in AI_DIGITAL_SOURCE_URIS):
                digital_source_ai_uri = c2pa_dst

        classification_info = _derive_audio_classification(
            base_analysis=analysis_result,
            digital_source_ai_uri=digital_source_ai_uri,
            ai_matches=ai_matches,
        )

        ai_tool_attr: Dict[str, Any] = {}
        if c2pa_res.get("verified") and c2pa_res.get("ai_generator"):
            ai_tool_attr = {
                "tool": c2pa_res["ai_generator"],
                "status": ATTRIBUTION_STATUS_VERIFIED,
                "evidence": [c2pa_res.get("summary") or "Verified C2PA audio generator claim."],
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
                "summary": f"Audio tags or XMP metadata indicate {primary.tool_name}.",
            }

        editor_attr: Dict[str, Any] = {}
        if c2pa_res.get("verified") and c2pa_res.get("editing_application"):
            editor_attr = {
                "application": c2pa_res["editing_application"],
                "status": ATTRIBUTION_STATUS_VERIFIED,
                "evidence": [c2pa_res.get("summary") or "Verified C2PA audio editing claim."],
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
                "summary": f"{primary_ed.tool_name}-related metadata was found in audio tags.",
            }

        return build_origin_attribution_summary(
            media_type="audio",
            classification_info=classification_info,
            ai_tool_attribution=ai_tool_attr,
            editing_app_attribution=editor_attr,
            metadata=metadata,
            c2pa_verification=c2pa_res,
            provenance_analysis=provenance_summary,
            filename=filename,
        )
    except Exception:
        aud_meta = analysis_result.get("audio_metadata") or {}
        fallback_meta = {
            "filename": filename,
            "container_format": aud_meta.get("audio_format") or "AUDIO",
            "format_tags": {},
            "id3_tags": {},
            "audio_stream": {
                "present": True,
                "sample_rate": aud_meta.get("sample_rate") or 0,
                "channels": aud_meta.get("channels") or 1,
                "codec": aud_meta.get("codec"),
            },
        }
        return build_origin_attribution_summary(
            media_type="audio",
            classification_info={
                "classification": (analysis_result.get("overall_assessment") or {}).get("label") or "Analyzed Audio",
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


def analyze_audio_bytes(
    audio_bytes: bytes,
    filename: Optional[str] = "upload.wav",
    registry: Optional[ModelRegistry] = None,
    artifact_dir: Optional[Path] = None,
    analysis_id: Optional[str] = None,
    segment_seconds: Optional[float] = None,
    include_gemini: bool = False,
) -> Dict[str, Any]:
    """Validate and analyze uploaded audio bytes safely using a temporary container file."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="rc_audio_"))
    try:
        suffix = Path(filename or "upload.wav").suffix.lower() or ".wav"
        tmp_path = tmp_dir / f"input{suffix}"
        tmp_path.write_bytes(audio_bytes)
        return analyze_audio_file(
            audio_path=tmp_path,
            original_filename=filename,
            registry=registry,
            artifact_dir=artifact_dir,
            analysis_id=analysis_id,
            segment_seconds=segment_seconds,
            include_gemini=include_gemini,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
