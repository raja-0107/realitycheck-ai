"""Server-side Groq API integration for structured image/media authenticity assessments."""

from __future__ import annotations

import base64
import io
import json
import logging
import mimetypes
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.config import get_groq_api_key, get_groq_model, get_groq_timeout_ms
from app.utils.file_validation import FileValidationError, validate_safe_subpath

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODELS: Tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

ALLOWED_CLASSIFICATIONS = (
    "REAL IMAGE",
    "AI-GENERATED IMAGE",
    "MANIPULATED IMAGE",
)

ALLOWED_RELIABILITY_LEVELS = ("High", "Medium", "Low")
ALLOWED_RISK_LEVELS = ("Low", "Medium", "High")

MAX_GROQ_IMAGE_BYTES = 3 * 1024 * 1024  # Safe under Groq 4 MB base64 data URI limit

SYSTEM_INSTRUCTION = """You are a digital media forensics analyst inside REALITYCHECK AI.
Your task is to evaluate the verified outputs from automated ML detection models, digital forensic checks, and any available Gemini investigation explanation, and produce a clear, non-technical IMAGE AUTHENTICITY ASSESSMENT.

MANDATORY CLASSIFICATION CATEGORIES (ONLY THESE THREE — NEVER USE "INCONCLUSIVE"):
1. "REAL IMAGE" — When the available model predictions and forensic evidence are more consistent with an original photograph.
2. "AI-GENERATED IMAGE" — When the AI detection model indicates that the image is likely synthetically generated.
3. "MANIPULATED IMAGE" — When the manipulation detection model and forensic indicators suggest digital editing or alteration.

STRICT CLASSIFICATION & CONFLICT HANDLING RULES:
1. NEVER output "INCONCLUSIVE", "UNKNOWN", or any fourth category. Your `classification` MUST ALWAYS be strictly one of: "REAL IMAGE", "AI-GENERATED IMAGE", or "MANIPULATED IMAGE".
2. Distinguish AI-generated content from image manipulation: do NOT automatically classify every edited image as AI-GENERATED IMAGE, and do NOT automatically classify every AI-generated image as MANIPULATED IMAGE.
3. When models produce conflicting predictions or insufficient/unavailable evidence:
   - Do NOT return INCONCLUSIVE.
   - Select the single category best supported by the available evidence.
   - Clearly explain WHY that category was selected and explicitly describe all conflicting, weak, or missing evidence in `explanation` and `limitations`.
   - Set `reliability` to "Low" when evidence conflicts or key models are unavailable/weak (never force "High" reliability when evidence is weak).
4. NEVER invent model predictions, fabricate forensic findings, or create artificial confidence percentages. Only cite predictions, scores, statuses, and forensic values actually present in the supplied JSON payload.
5. If any model has status "unavailable" or predicted_class is null, explicitly note that its automated prediction was unavailable without fabricating a percentage.
6. In `confidence_summary`, display each available model's actual confidence score separately (e.g., AI detection vs manipulation detection) and clarify that model confidence is not definitive proof.
7. Set `reliability` strictly to "High", "Medium", or "Low" based on evidence consistency and model availability.
8. Set `overall_risk_level` to "Low", "Medium", or "High".
9. When `origin_attribution` is provided, clearly state the predicted generating or editing application in `explanation` (for example: "image appears AI-generated using ChatGPT / OpenAI" or "Google Gemini" or "manipulated using Adobe Photoshop"), explain its supporting evidence tier (C2PA credentials, embedded metadata, filename hint, or forensic/container profile), and NEVER output "Unknown" as a predicted application.

Return ONLY valid JSON matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "classification": "REAL IMAGE | AI-GENERATED IMAGE | MANIPULATED IMAGE",
  "reliability": "High | Medium | Low",
  "explanation": "Clear explanation of why this classification was selected using actual model predictions and forensic findings, including any conflicting or weak evidence.",
  "evidence_ai_detection": "Actual AI detection prediction, confidence, and what it indicates (or unavailable status).",
  "evidence_manipulation_detection": "Actual manipulation detection prediction, confidence, and what it indicates (or unavailable status).",
  "evidence_forensic_analysis": "Actual findings from ELA, EXIF metadata, noise analysis, compression analysis, and Gemini explanation if provided.",
  "contradicting_or_mixed_evidence": "Clear explanation of any contradicting or weak evidence across models/forensics, or state that findings are consistent.",
  "confidence_summary": "Separate display of actual model confidence scores where available, without inventing artificial values.",
  "limitations": ["Concrete uncertainty, conflicting evidence, or limitation 1", "Concrete uncertainty or limitation 2"],
  "recommended_next_steps": ["Practical verification step 1"],
  "overall_risk_level": "Low | Medium | High",
  "possibilities": [
    {
      "title": "Possible explanation title",
      "supporting_evidence": ["Observed supporting finding"],
      "contradicting_evidence": ["Observed contradicting finding"],
      "evidence_strength": "Strong | Moderate | Weak | Insufficient / Not Supported",
      "evidence_basis": "Short factual note grounded in actual metrics"
    }
  ]
}"""


class PossibilityEvidenceItem(BaseModel):
    """Structured interpretation possibility grounded strictly in observed evidence."""

    title: str = Field(description="Clear title for this possible explanation.")
    supporting_evidence: List[str] = Field(
        default_factory=list,
        description="Observed findings from the actual analysis that support this possibility.",
    )
    contradicting_evidence: List[str] = Field(
        default_factory=list,
        description="Observed findings from the actual analysis that contradict or weaken this possibility.",
    )
    evidence_strength: str = Field(
        default="Insufficient / Not Supported",
        description="Evidence strength grounded in actual data: 'Strong', 'Moderate', 'Weak', or 'Insufficient / Not Supported'.",
    )
    evidence_basis: Optional[str] = Field(
        default=None,
        description="Short factual note explaining why this evidence strength applies without inventing probabilities.",
    )


class GroqExplanationSchema(BaseModel):
    """Structured authenticity assessment returned by Groq API (with legacy compatibility fields)."""

    classification: Optional[str] = Field(
        default=None,
        description="Strictly one of: 'REAL IMAGE', 'AI-GENERATED IMAGE', or 'MANIPULATED IMAGE'. Never 'INCONCLUSIVE'.",
    )
    reliability: Optional[str] = Field(
        default=None,
        description="Strictly one of: 'High', 'Medium', or 'Low' based on evidence consistency and availability.",
    )
    explanation: Optional[str] = Field(
        default=None,
        description="Clear explanation of why the classification was selected grounded strictly in actual results.",
    )
    evidence_ai_detection: Optional[str] = Field(
        default=None,
        description="Evidence from AI-generated detection model.",
    )
    evidence_manipulation_detection: Optional[str] = Field(
        default=None,
        description="Evidence from image manipulation detection model.",
    )
    evidence_forensic_analysis: Optional[str] = Field(
        default=None,
        description="Evidence from ELA, EXIF, noise, and compression forensic checks (plus Gemini context if present).",
    )
    contradicting_or_mixed_evidence: Optional[str] = Field(
        default=None,
        description="Findings that contradict or weaken the selected classification.",
    )
    confidence_summary: Optional[str] = Field(
        default=None,
        description="Separate display of actual model confidence scores without artificial values.",
    )
    limitations: List[str] = Field(
        default_factory=list,
        description="Important technical caveats, conflicting evidence, and uncertainties grounded in results.",
    )
    recommended_next_steps: List[str] = Field(
        default_factory=list,
        description="Practical follow-up verification steps for the user.",
    )
    overall_risk_level: Optional[str] = Field(
        default=None,
        description="Strictly one of: 'Low', 'Medium', or 'High'.",
    )
    possibilities: List[PossibilityEvidenceItem] = Field(
        default_factory=list,
        description="Optional balanced interpretation possibilities grounded in observed evidence.",
    )

    # Legacy compatibility fields (accepted if provided directly in tests or callers, or populated automatically)
    what_was_detected: Optional[str] = Field(default=None)
    what_it_means: Optional[str] = Field(default=None)
    why_it_matters: Optional[str] = Field(default=None)
    confidence_explanation: Optional[str] = Field(default=None)
    important_evidence: List[str] = Field(default_factory=list)
    overall_assessment: Optional[str] = Field(default=None)
    suspicious_indicators_summary: Optional[str] = Field(default=None)
    forensic_findings_explanation: Optional[str] = Field(default=None)
    supporting_and_contradicting_findings: Optional[str] = Field(default=None)
    final_assessment: Optional[str] = Field(default=None)


def _compact_classifier(clf: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(clf, dict):
        return None
    conf = clf.get("confidence")
    probs = clf.get("class_probabilities")
    probs_pct = None
    if isinstance(probs, dict):
        probs_pct = {
            str(k): round(float(v) * 100.0, 2)
            for k, v in probs.items()
            if isinstance(v, (int, float))
        }
    return {
        "model": clf.get("model"),
        "status": clf.get("status"),
        "predicted_class": clf.get("predicted_class"),
        "confidence": conf,
        "confidence_percent": round(float(conf) * 100.0, 2) if isinstance(conf, (int, float)) else None,
        "class_probabilities": probs,
        "class_probabilities_percent": probs_pct,
        "reason": clf.get("reason"),
    }


def _compact_forensics(forensics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(forensics, dict):
        return {}
    out: Dict[str, Any] = {}
    ela = forensics.get("ela")
    if isinstance(ela, dict):
        out["ela"] = {
            "status": ela.get("status"),
            "source_format": ela.get("source_format"),
            "recompress_quality": ela.get("recompress_quality"),
            "mean_error": ela.get("mean_error"),
            "max_error": ela.get("max_error"),
            "regional_variance_ratio": ela.get("regional_variance_ratio"),
            "high_difference_ratio": ela.get("high_difference_ratio"),
            "indicator_level": ela.get("indicator_level"),
            "caveats": ela.get("caveats"),
        }
    exif = forensics.get("exif")
    if isinstance(exif, dict):
        out["exif"] = {
            "status": exif.get("status"),
            "exif_present": exif.get("exif_present"),
            "camera_make": exif.get("camera_make"),
            "camera_model": exif.get("camera_model"),
            "software": exif.get("software"),
            "datetime": exif.get("datetime"),
            "gps_present": exif.get("gps_present"),
            "software_hints_detected": exif.get("software_hints_detected"),
            "caveats": exif.get("caveats"),
        }
    noise = forensics.get("noise_analysis")
    if isinstance(noise, dict):
        out["noise_analysis"] = {
            "status": noise.get("status"),
            "mean_residual": noise.get("mean_residual"),
            "std_residual": noise.get("std_residual"),
            "laplacian_variance": noise.get("laplacian_variance"),
            "regional_block_std": noise.get("regional_block_std"),
            "indicator_level": noise.get("indicator_level"),
            "caveats": noise.get("caveats"),
        }
    jpeg = forensics.get("jpeg_analysis")
    if isinstance(jpeg, dict):
        out["compression_analysis"] = {
            "status": jpeg.get("status"),
            "native_jpeg_tables_present": jpeg.get("native_jpeg_tables_present"),
            "quantization_table_count": jpeg.get("quantization_table_count"),
            "luminance_mean_qstep": jpeg.get("luminance_mean_qstep"),
            "chrominance_mean_qstep": jpeg.get("chrominance_mean_qstep"),
            "blockiness_8x8_ratio": jpeg.get("blockiness_8x8_ratio"),
            "closest_recompression_quality": jpeg.get("closest_recompression_quality"),
            "indicator_level": jpeg.get("indicator_level"),
            "caveats": jpeg.get("caveats"),
        }
    fft = forensics.get("fft_analysis")
    if isinstance(fft, dict):
        out["fft_analysis"] = {
            "status": fft.get("status"),
            "spectral_spike_ratio": fft.get("spectral_spike_ratio"),
            "periodic_peak_ratio": fft.get("periodic_peak_ratio"),
            "high_to_low_ratio": fft.get("high_to_low_ratio"),
            "indicator_level": fft.get("indicator_level"),
        }
    dcomp = forensics.get("double_compression")
    if isinstance(dcomp, dict):
        out["double_compression"] = {
            "status": dcomp.get("status"),
            "peak_ghost_quality": dcomp.get("peak_ghost_quality"),
            "ghost_contrast_ratio": dcomp.get("ghost_contrast_ratio"),
            "double_compression_suspected": dcomp.get("double_compression_suspected"),
            "indicator_level": dcomp.get("indicator_level"),
        }
    cm = forensics.get("copy_move")
    if isinstance(cm, dict):
        out["copy_move"] = {
            "status": cm.get("status"),
            "coherent_cluster_count": cm.get("coherent_cluster_count"),
            "clustered_match_pairs": cm.get("clustered_match_pairs"),
            "largest_cluster_pairs": cm.get("largest_cluster_pairs"),
            "indicator_level": cm.get("indicator_level"),
        }
    return out


def _compact_gemini_context(gemini_data: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract existing Gemini investigation explanation context if available."""
    if not isinstance(gemini_data, dict):
        return None
    if gemini_data.get("status") != "completed":
        return None
    if gemini_data.get("provider") == "groq":
        return None
    return {
        "model": gemini_data.get("model"),
        "what_was_detected": gemini_data.get("what_was_detected"),
        "what_it_means": gemini_data.get("what_it_means"),
        "forensic_findings_explanation": gemini_data.get("forensic_findings_explanation"),
        "supporting_and_contradicting_findings": gemini_data.get("supporting_and_contradicting_findings"),
        "confidence_explanation": gemini_data.get("confidence_explanation"),
        "overall_assessment": gemini_data.get("overall_assessment"),
        "final_assessment": gemini_data.get("final_assessment"),
        "limitations": gemini_data.get("limitations") or [],
    }


def build_groq_technical_summary(
    analysis_result: Dict[str, Any],
    gemini_explanation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract a faithful, compact summary of real analysis outputs (plus optional Gemini context) for Groq."""
    media_type = str(analysis_result.get("media_type", "unknown")).lower()
    base: Dict[str, Any] = {
        "analysis_id": analysis_result.get("analysis_id"),
        "media_type": media_type,
        "status": analysis_result.get("status"),
        "processing_time_ms": analysis_result.get("processing_time_ms"),
        "overall_assessment": analysis_result.get("overall_assessment"),
        "limitations": analysis_result.get("limitations") or [],
    }

    gemini_ctx = _compact_gemini_context(
        gemini_explanation
        or analysis_result.get("gemini_investigation_explanation")
        or analysis_result.get("gemini_explanation")
    )
    if gemini_ctx is not None:
        base["gemini_investigation_explanation"] = gemini_ctx

    origin_attr = analysis_result.get("origin_attribution")
    if isinstance(origin_attr, dict):
        base["origin_attribution"] = {
            "primary_application": origin_attr.get("primary_application"),
            "primary_category": origin_attr.get("primary_category"),
            "primary_status": origin_attr.get("primary_status"),
            "primary_statement": origin_attr.get("primary_statement"),
            "prediction_basis": origin_attr.get("prediction_basis"),
            "ai_generation_tool": (origin_attr.get("ai_generation_attribution") or {}).get("tool"),
            "ai_generation_status": (origin_attr.get("ai_generation_attribution") or {}).get("status"),
            "editing_application": (origin_attr.get("editing_application_attribution") or {}).get("application"),
            "editing_status": (origin_attr.get("editing_application_attribution") or {}).get("status"),
            "c2pa_verification": origin_attr.get("c2pa_verification"),
        }

    if media_type == "image":
        xai = analysis_result.get("explainability") or {}
        base["file_information"] = analysis_result.get("file_information")
        base["ai_detection"] = _compact_classifier(analysis_result.get("ai_detection"))
        base["manipulation_detection"] = _compact_classifier(
            analysis_result.get("manipulation_detection")
        )
        base["forensic_analysis"] = _compact_forensics(
            analysis_result.get("forensic_analysis")
        )
        base["explainability_summary"] = {
            "gradcam_available": bool(xai.get("gradcam_available")),
            "target_model": xai.get("target_model"),
            "secondary_model": xai.get("secondary_model"),
            "unet_available": bool(xai.get("unet_available")),
            "suspicious_area_ratio": xai.get("suspicious_area_ratio"),
            "reason": xai.get("reason"),
        }
        return base

    if media_type == "video":
        frames = analysis_result.get("frame_results") or []
        flagged = [f for f in frames if f.get("suspicious_indicator")]
        sample_frames = (flagged[:6] + [f for f in frames if not f.get("suspicious_indicator")][:4])[:10]
        base["video_information"] = analysis_result.get("video_information")
        base["analysis_summary"] = analysis_result.get("analysis_summary")
        base["sampled_frame_highlights"] = [
            {
                "frame_number": fr.get("frame_number"),
                "timestamp_seconds": fr.get("timestamp_seconds"),
                "timestamp_formatted": fr.get("timestamp_formatted"),
                "suspicious_indicator": fr.get("suspicious_indicator"),
                "status": fr.get("status"),
                "ai_detection": _compact_classifier(fr.get("ai_detection")),
                "manipulation_detection": _compact_classifier(
                    fr.get("manipulation_detection")
                ),
                "forensic_indicators": _compact_forensics(fr.get("forensic_findings")),
            }
            for fr in sample_frames
        ]
        return base

    if media_type == "audio":
        segments = analysis_result.get("segments") or []
        elevated = [s for s in segments if s.get("indicator") == "elevated"]
        normal = [s for s in segments if s.get("indicator") != "elevated"]
        selected_segments = (elevated[:8] + normal[:4])[:12]
        selected_segments.sort(key=lambda s: s.get("segment_index", 0))
        base["file_information"] = analysis_result.get("file_information")
        base["audio_metadata"] = analysis_result.get("audio_metadata")
        base["synthetic_audio_detection"] = _compact_classifier(
            analysis_result.get("synthetic_audio_detection")
        )
        base["spectral_features"] = analysis_result.get("spectral_features")
        base["noise_analysis"] = analysis_result.get("noise_analysis")
        base["total_segments"] = len(segments)
        base["elevated_segments_count"] = len(elevated)
        base["segment_highlights"] = selected_segments
        return base

    base["raw_summary"] = {
        k: v
        for k, v in analysis_result.items()
        if k not in {"waveform_points", "frame_results"}
    }
    return base


def _is_vision_model(model_name: str) -> bool:
    lowered = model_name.lower()
    return any(
        tok in lowered
        for tok in ("vision", "llama-4", "scout", "maverick", "qwen", "llava", "-vl")
    )


def _load_visual_attachment(
    analysis_result: Dict[str, Any],
    artifact_dir: Optional[Path],
) -> Optional[Tuple[bytes, str]]:
    """Load and size-bound the saved preview image (or representative video frame) for vision Groq models."""
    if artifact_dir is None or not artifact_dir.is_dir():
        return None

    media_type = str(analysis_result.get("media_type", "")).lower()
    rel_path: Optional[str] = None
    if media_type == "image":
        rel_path = (analysis_result.get("explainability") or {}).get("original_preview_path") or "original_preview.png"
    elif media_type == "video":
        frames = analysis_result.get("frame_results") or []
        completed = [f for f in frames if f.get("status") == "completed" and f.get("preview_path")]
        flagged = [f for f in completed if f.get("suspicious_indicator")]
        chosen = (flagged or completed or [None])[0]
        if chosen:
            rel_path = chosen.get("preview_path")

    if not rel_path:
        return None

    try:
        resolved = validate_safe_subpath(artifact_dir, artifact_dir / str(rel_path))
        if not resolved.is_file():
            return None
        raw = resolved.read_bytes()
        if not raw:
            return None
        guessed_mime, _ = mimetypes.guess_type(str(resolved))
        mime_type = guessed_mime if guessed_mime in {"image/png", "image/jpeg", "image/webp"} else "image/png"

        if len(raw) <= MAX_GROQ_IMAGE_BYTES:
            return raw, mime_type

        from PIL import Image as PILImage

        with PILImage.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((1280, 1280))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85, optimize=True)
            compressed = buf.getvalue()
            if 0 < len(compressed) <= MAX_GROQ_IMAGE_BYTES:
                return compressed, "image/jpeg"
        return None
    except (FileValidationError, OSError):
        return None


def _unavailable_response(model_name: str, reason: str, status: str = "unavailable") -> Dict[str, Any]:
    return {
        "status": status,
        "provider": "groq",
        "model": model_name,
        "reason": reason,
        "generated_at": None,
        "classification": None,
        "reliability": None,
        "explanation": None,
        "evidence_ai_detection": None,
        "evidence_manipulation_detection": None,
        "evidence_forensic_analysis": None,
        "contradicting_or_mixed_evidence": None,
        "confidence_summary": None,
        "what_was_detected": None,
        "what_it_means": None,
        "why_it_matters": None,
        "confidence_explanation": None,
        "suspicious_indicators_summary": None,
        "forensic_findings_explanation": None,
        "supporting_and_contradicting_findings": None,
        "possibilities": [],
        "final_assessment": None,
        "overall_risk_level": None,
        "important_evidence": [],
        "overall_assessment": None,
        "limitations": [],
        "recommended_next_steps": [],
    }


class _HttpxCompletions:
    """Lightweight OpenAI-compatible Groq Chat Completions client backed by httpx."""

    def __init__(self, api_key: str, timeout_sec: float) -> None:
        self._api_key = api_key
        self._timeout_sec = timeout_sec

    def create(self, **kwargs: Any) -> Any:
        import httpx

        payload: Dict[str, Any] = {
            "model": kwargs["model"],
            "messages": kwargs["messages"],
            "temperature": kwargs.get("temperature", 0.2),
        }
        if "response_format" in kwargs and kwargs["response_format"] is not None:
            payload["response_format"] = kwargs["response_format"]

        with httpx.Client(timeout=self._timeout_sec) as client:
            resp = client.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if resp.status_code >= 400:
            body_preview = resp.text[:400]
            raise RuntimeError(f"{resp.status_code} Groq API error: {body_preview}")

        body = resp.json()
        choices = body.get("choices") or []
        content = ""
        if choices:
            content = ((choices[0].get("message") or {}).get("content")) or ""
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _HttpxGroqClient:
    def __init__(self, api_key: str, timeout_ms: int) -> None:
        timeout_sec = max(5.0, float(timeout_ms) / 1000.0)
        self.chat = SimpleNamespace(completions=_HttpxCompletions(api_key, timeout_sec))


def _default_client_factory(api_key: str, timeout_ms: int) -> Any:
    try:
        from groq import Groq

        return Groq(
            api_key=api_key,
            timeout=max(5.0, float(timeout_ms) / 1000.0),
        )
    except ImportError:
        return _HttpxGroqClient(api_key=api_key, timeout_ms=timeout_ms)


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "503",
            "502",
            "500",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "connection",
            "reset by peer",
            "over capacity",
        )
    )


def _is_model_not_found_error(exc: Exception) -> bool:
    lowered = str(exc).lower()
    return "404" in lowered or "model_not_found" in lowered or "does not exist" in lowered


def _sanitize_error_reason(exc: Exception, api_key: str, model_name: str = "") -> str:
    raw = f"{type(exc).__name__}: {exc}"
    if api_key:
        raw = raw.replace(api_key, "[REDACTED]")
    lowered = raw.lower()
    active_model = model_name or DEFAULT_GROQ_MODEL
    if "401" in lowered or "invalid_api_key" in lowered or "unauthorized" in lowered:
        return "Groq API rejected the configured GROQ_API_KEY (invalid or unauthorized key)."
    if "403" in lowered or "permission_denied" in lowered or "access denied" in lowered:
        return "Groq API request was denied (check GROQ_API_KEY permissions)."
    if "404" in lowered or "model_not_found" in lowered or "does not exist" in lowered:
        return f"Requested Groq model '{active_model}' was not found or is unsupported for your API key."
    if "429" in lowered or "rate_limit" in lowered or "resource_exhausted" in lowered:
        return "Groq API rate limit or quota exceeded; please retry shortly."
    if "400" in lowered or "bad_request" in lowered:
        return f"Groq API rejected the request parameters for model '{active_model}'."
    if "timeout" in lowered or "timed out" in lowered or isinstance(exc, TimeoutError):
        return "Groq API request timed out before receiving a response. Please retry."
    if any(tok in lowered for tok in ("connect", "network", "dns", "name resolution", "unreachable", "socket")):
        return "Network error while contacting the Groq API. Check internet access and retry."
    return f"Groq explanation request failed ({type(exc).__name__})."


def _extract_primary_signals(analysis_result: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    if not isinstance(analysis_result, dict):
        return {}, {}, {}
    media_type = str(analysis_result.get("media_type", "image")).lower()
    if media_type == "video":
        frames = [f for f in (analysis_result.get("frame_results") or []) if f.get("status") == "completed"]
        flagged = [f for f in frames if f.get("suspicious_indicator")]
        rep = (flagged or frames or [{}])[0]
        return (
            rep.get("ai_detection") or {},
            rep.get("manipulation_detection") or {},
            rep.get("forensic_findings") or {},
        )
    if media_type == "audio":
        return (
            analysis_result.get("synthetic_audio_detection") or {},
            analysis_result.get("synthetic_speech_detection") or {},
            {"noise_analysis": analysis_result.get("noise_analysis") or {}},
        )
    return (
        analysis_result.get("ai_detection") or {},
        analysis_result.get("manipulation_detection") or {},
        analysis_result.get("forensic_analysis") or {},
    )


def _fallback_classification_from_evidence(analysis_result: Optional[Dict[str, Any]]) -> str:
    """Deterministically choose the best-supported category among the 3 allowed classes (never INCONCLUSIVE)."""
    ai_det, manip_det, forensics = _extract_primary_signals(analysis_result)

    ai_score = 0.0
    manip_score = 0.0
    real_score = 0.0

    ai_pred = str(ai_det.get("predicted_class") or "").lower()
    ai_conf = float(ai_det.get("confidence")) if isinstance(ai_det.get("confidence"), (int, float)) else 0.0
    if ai_det.get("status") == "completed" and ai_pred:
        if any(k in ai_pred for k in ("ai", "synthetic", "fake", "generated", "spoof")):
            ai_score += max(0.35, ai_conf)
        elif any(k in ai_pred for k in ("real", "human", "authentic", "original")):
            real_score += max(0.35, ai_conf)

    manip_pred = str(manip_det.get("predicted_class") or "").lower()
    manip_conf = float(manip_det.get("confidence")) if isinstance(manip_det.get("confidence"), (int, float)) else 0.0
    if manip_det.get("status") == "completed" and manip_pred:
        if any(k in manip_pred for k in ("manip", "edit", "tamper", "fake", "splic")):
            manip_score += max(0.35, manip_conf)
        elif any(k in manip_pred for k in ("unmanip", "real", "authentic", "original")):
            real_score += max(0.25, manip_conf * 0.7)

    ela_lvl = str((forensics.get("ela") or {}).get("indicator_level") or "").lower()
    noise_lvl = str((forensics.get("noise_analysis") or {}).get("indicator_level") or "").lower()
    jpeg_lvl = str((forensics.get("jpeg_analysis") or {}).get("indicator_level") or "").lower()
    exif = forensics.get("exif") or {}

    if ela_lvl == "elevated":
        manip_score += 0.25
    elif ela_lvl == "moderate":
        manip_score += 0.1
    elif ela_lvl == "low":
        real_score += 0.1

    if noise_lvl == "elevated":
        manip_score += 0.2
    elif noise_lvl == "low":
        real_score += 0.1

    if jpeg_lvl == "elevated":
        manip_score += 0.1
    if exif.get("software_hints_detected"):
        manip_score += 0.2
    elif exif.get("exif_present"):
        real_score += 0.1

    if ai_score > manip_score and ai_score >= real_score:
        return "AI-GENERATED IMAGE"
    if manip_score > real_score and manip_score >= ai_score:
        return "MANIPULATED IMAGE"
    return "REAL IMAGE"


def _normalize_classification(
    raw: Optional[str],
    analysis_result: Optional[Dict[str, Any]] = None,
) -> str:
    if raw:
        cleaned = raw.strip().upper()
        for option in ALLOWED_CLASSIFICATIONS:
            if cleaned == option:
                return option
        if "INCONCLUSIVE" not in cleaned and "INSUFFICIENT" not in cleaned and "CONFLICT" not in cleaned and "UNCLEAR" not in cleaned:
            if "AI" in cleaned or "SYNTHETIC" in cleaned or "GENERATED" in cleaned:
                return "AI-GENERATED IMAGE"
            if "MANIPULAT" in cleaned or "EDIT" in cleaned or "TAMPER" in cleaned or "SPLIC" in cleaned:
                return "MANIPULATED IMAGE"
            if "REAL" in cleaned or "ORIGINAL" in cleaned or "AUTHENTIC" in cleaned:
                return "REAL IMAGE"
    return _fallback_classification_from_evidence(analysis_result)


def _normalize_reliability(
    raw: Optional[str],
    analysis_result: Optional[Dict[str, Any]] = None,
) -> str:
    ai_det, manip_det, forensics = _extract_primary_signals(analysis_result)
    ai_avail = ai_det.get("status") == "completed" and bool(ai_det.get("predicted_class"))
    manip_avail = manip_det.get("status") == "completed" and bool(manip_det.get("predicted_class"))
    ai_conf = float(ai_det.get("confidence")) if isinstance(ai_det.get("confidence"), (int, float)) else 0.0
    manip_conf = float(manip_det.get("confidence")) if isinstance(manip_det.get("confidence"), (int, float)) else 0.0

    ai_pred = str(ai_det.get("predicted_class") or "").lower()
    manip_pred = str(manip_det.get("predicted_class") or "").lower()
    ai_susp = ai_avail and any(k in ai_pred for k in ("ai", "synthetic", "fake", "generated"))
    manip_susp = manip_avail and any(k in manip_pred for k in ("manip", "edit", "tamper", "fake"))
    ela_elevated = str((forensics.get("ela") or {}).get("indicator_level") or "").lower() == "elevated"

    has_conflict = (ai_susp and manip_avail and not manip_susp) or (manip_susp and ai_avail and not ai_susp)
    weak_conf = (ai_avail and ai_conf < 0.65) or (manip_avail and manip_conf < 0.65)
    missing_models = not ai_avail or not manip_avail

    resolved = None
    if raw:
        lowered = raw.strip().lower()
        for lvl in ALLOWED_RELIABILITY_LEVELS:
            if lowered == lvl.lower():
                resolved = lvl
                break
        if resolved is None:
            if "high" in lowered:
                resolved = "High"
            elif "med" in lowered or "mod" in lowered:
                resolved = "Medium"
            elif "low" in lowered:
                resolved = "Low"

    if resolved is None:
        if has_conflict or (not ai_avail and not manip_avail) or weak_conf:
            resolved = "Low"
        elif missing_models or (ai_susp and not ela_elevated) or (manip_susp and not ela_elevated):
            resolved = "Medium"
        else:
            resolved = "High"

    # Never allow High reliability when models conflict, confidence is weak, or both models are missing
    if resolved == "High" and (has_conflict or weak_conf or (not ai_avail and not manip_avail)):
        resolved = "Low"
    elif resolved == "High" and missing_models:
        resolved = "Medium"

    return resolved


def _normalize_risk_level(raw: Optional[str], classification: str) -> str:
    if raw:
        lowered = raw.strip().lower()
        for level in ALLOWED_RISK_LEVELS:
            if lowered == level.lower():
                return level
        if "high" in lowered:
            return "High"
        if "medium" in lowered or "moderate" in lowered:
            return "Medium"
        if "low" in lowered:
            return "Low"
    if classification == "REAL IMAGE":
        return "Low"
    return "High"


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Groq returned non-JSON content.")


def _enrich_compatibility_fields(
    data: Dict[str, Any],
    analysis_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ensure both the new 3-category authenticity fields + Reliability and legacy fields are populated."""
    classification = _normalize_classification(
        data.get("classification") or data.get("final_assessment"),
        analysis_result=analysis_result,
    )
    reliability = _normalize_reliability(
        data.get("reliability"),
        analysis_result=analysis_result,
    )
    explanation = (
        data.get("explanation")
        or data.get("overall_assessment")
        or data.get("what_it_means")
        or ""
    ).strip()
    confidence_summary = (
        data.get("confidence_summary")
        or data.get("confidence_explanation")
        or ""
    ).strip()

    ev_ai = (data.get("evidence_ai_detection") or "").strip()
    ev_manip = (data.get("evidence_manipulation_detection") or "").strip()
    ev_forensic = (data.get("evidence_forensic_analysis") or "").strip()
    contradict = (data.get("contradicting_or_mixed_evidence") or "").strip()

    important_evidence = list(data.get("important_evidence") or [])
    if not important_evidence:
        if ev_ai:
            important_evidence.append(f"AI Detection: {ev_ai}")
        if ev_manip:
            important_evidence.append(f"Manipulation Detection: {ev_manip}")
        if ev_forensic:
            important_evidence.append(f"Forensic Analysis: {ev_forensic}")

    risk_level = _normalize_risk_level(data.get("overall_risk_level"), classification)

    data["classification"] = classification
    data["reliability"] = reliability
    data["explanation"] = explanation or data.get("what_was_detected") or "No summary generated."
    data["evidence_ai_detection"] = ev_ai or None
    data["evidence_manipulation_detection"] = ev_manip or None
    data["evidence_forensic_analysis"] = ev_forensic or None
    data["contradicting_or_mixed_evidence"] = contradict or None
    data["confidence_summary"] = confidence_summary or None
    data["overall_risk_level"] = risk_level

    # Populate legacy fields consistently for PDF reports, dashboard insights, and compatibility
    data["final_assessment"] = classification
    if not data.get("what_was_detected"):
        parts = [p for p in (ev_ai, ev_manip) if p]
        data["what_was_detected"] = f"Classification: {classification}. " + (
            " ".join(parts) if parts else data["explanation"]
        )
    if not data.get("what_it_means"):
        data["what_it_means"] = data["explanation"]
    if not data.get("why_it_matters"):
        data["why_it_matters"] = contradict or ev_forensic or data["explanation"]
    if not data.get("confidence_explanation"):
        data["confidence_explanation"] = (
            confidence_summary
            or "Automated model confidence scores reflect classifier output rather than definitive proof."
        )
    if not data.get("suspicious_indicators_summary"):
        data["suspicious_indicators_summary"] = data["explanation"]
    if not data.get("forensic_findings_explanation"):
        data["forensic_findings_explanation"] = ev_forensic or data["explanation"]
    if not data.get("supporting_and_contradicting_findings"):
        data["supporting_and_contradicting_findings"] = contradict or ev_forensic or data["explanation"]
    if not data.get("overall_assessment"):
        data["overall_assessment"] = data["explanation"]
    data["important_evidence"] = important_evidence
    return data


def _build_messages(
    prompt: str,
    model_name: str,
    visual_attachment: Optional[Tuple[bytes, str]],
    allow_vision: bool = True,
) -> List[Dict[str, Any]]:
    if allow_vision and visual_attachment is not None and _is_vision_model(model_name):
        img_bytes, mime_type = visual_attachment
        b64 = base64.b64encode(img_bytes).decode("ascii")
        user_content: Any = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
            },
        ]
    else:
        user_content = prompt

    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]


def explain_analysis_with_groq(
    analysis_result: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client_factory: Optional[Callable[[str, int], Any]] = None,
    max_retries: int = 2,
    artifact_dir: Optional[Path] = None,
    gemini_explanation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a structured authenticity assessment from real ML/forensic outputs via Groq API."""
    explicit_model = model is not None
    resolved_model = (model or get_groq_model() or DEFAULT_GROQ_MODEL).strip()

    resolved_key = (api_key if api_key is not None else get_groq_api_key()).strip()
    if not resolved_key:
        return _unavailable_response(
            model_name=resolved_model,
            reason="GROQ_API_KEY is not configured in backend environment variables.",
            status="unavailable",
        )

    if not analysis_result or "media_type" not in analysis_result:
        return _unavailable_response(
            model_name=resolved_model,
            reason="Valid analysis_result payload is required to generate a Groq explanation.",
            status="failed",
        )

    technical_summary = build_groq_technical_summary(
        analysis_result,
        gemini_explanation=gemini_explanation,
    )
    visual_attachment = _load_visual_attachment(analysis_result, artifact_dir)

    prompt = (
        "Evaluate the verified REALITYCHECK AI detection and forensic analysis JSON below"
        + (" together with the attached media preview" if visual_attachment and _is_vision_model(resolved_model) else "")
        + ". Classify the result strictly as ONE of REAL IMAGE, AI-GENERATED IMAGE, or MANIPULATED IMAGE "
        "(NEVER output INCONCLUSIVE) based on the strongest available evidence, and set reliability to High, Medium, or Low. "
        "Respond with JSON only:\n\n"
        f"{json.dumps(technical_summary, indent=2, default=str)}"
    )

    factory = client_factory or _default_client_factory
    client = factory(resolved_key, get_groq_timeout_ms())

    candidate_models = [resolved_model]
    if not explicit_model:
        for fallback in FALLBACK_GROQ_MODELS:
            if fallback not in candidate_models:
                candidate_models.append(fallback)

    last_exc: Optional[Exception] = None
    active_model = resolved_model

    for model_idx, candidate_model in enumerate(candidate_models):
        active_model = candidate_model
        allow_vision = True
        for attempt in range(max_retries + 1):
            try:
                messages = _build_messages(
                    prompt=prompt,
                    model_name=candidate_model,
                    visual_attachment=visual_attachment,
                    allow_vision=allow_vision,
                )
                response = client.chat.completions.create(
                    model=candidate_model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                )

                parsed_obj = getattr(response, "parsed", None)
                if isinstance(parsed_obj, GroqExplanationSchema):
                    raw_data = parsed_obj.model_dump()
                elif isinstance(parsed_obj, dict):
                    raw_data = GroqExplanationSchema(**parsed_obj).model_dump()
                else:
                    choices = getattr(response, "choices", None) or []
                    msg = getattr(choices[0], "message", None) if choices else None
                    raw_content = (getattr(msg, "content", None) or "").strip()
                    if not raw_content:
                        raise ValueError("Groq returned an empty response body.")
                    raw_data = GroqExplanationSchema(**_extract_json_payload(raw_content)).model_dump()

                enriched = _enrich_compatibility_fields(raw_data, analysis_result=analysis_result)

                return {
                    "status": "completed",
                    "provider": "groq",
                    "model": candidate_model,
                    "reason": None,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    **enriched,
                }
            except Exception as exc:
                last_exc = exc
                lowered = str(exc).lower()
                if allow_vision and visual_attachment is not None and _is_vision_model(candidate_model) and ("image" in lowered or "multimodal" in lowered):
                    allow_vision = False
                    continue
                if attempt < max_retries and _is_transient_error(exc):
                    time.sleep(0.5 * (2**attempt))
                    continue
                break

        if last_exc and _is_model_not_found_error(last_exc) and model_idx + 1 < len(candidate_models):
            continue
        break

    logger.warning("Groq explanation error: %s", type(last_exc).__name__ if last_exc else "Unknown")
    return _unavailable_response(
        model_name=active_model,
        reason=_sanitize_error_reason(
            last_exc or RuntimeError("Unknown error"),
            resolved_key,
            model_name=active_model,
        ),
        status="failed",
    )


def attach_groq_explanation(
    analysis_result: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client_factory: Optional[Callable[[str, int], Any]] = None,
    artifact_dir: Optional[Path] = None,
    gemini_explanation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute and attach Groq authenticity explanation on a completed analysis result."""
    explanation = explain_analysis_with_groq(
        analysis_result=analysis_result,
        api_key=api_key,
        model=model,
        client_factory=client_factory,
        artifact_dir=artifact_dir,
        gemini_explanation=gemini_explanation,
    )
    updated = dict(analysis_result)
    updated["groq_explanation"] = explanation
    updated["gemini_explanation"] = explanation
    return updated
