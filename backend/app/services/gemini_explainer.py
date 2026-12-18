"""Server-side Google Gemini API integration (preserved alongside Groq assessment workflow)."""

from __future__ import annotations

import json
import logging
import mimetypes
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.attribution.attribution_explainer import (
    ATTRIBUTION_SYSTEM_INSTRUCTION,
    attach_attribution_gemini_explanation,
    build_attribution_gemini_prompt,
    build_attribution_technical_summary,
    enforce_attribution_explanation_guardrails,
    explain_attribution_with_gemini,
    is_attribution_payload,
)
from app.core.config import get_gemini_api_key, get_gemini_model, settings
from app.services.groq_explainer import (
    PossibilityEvidenceItem,
    build_groq_technical_summary,
)
from app.utils.file_validation import FileValidationError, validate_safe_subpath

logger = logging.getLogger(__name__)

PROHIBITED_DEPRECATED_MODELS = frozenset(
    {
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-pro",
        "gemini-2.0-flash",
        "gemini-2.0-pro",
        "gemini-2.0-flash-thinking",
    }
)

MAX_GEMINI_IMAGE_BYTES = 15 * 1024 * 1024

SYSTEM_INSTRUCTION = """You are a digital media forensics communicator inside REALITYCHECK AI.
Inspect the provided media preview (when attached) alongside the verified technical outputs from automated ML detectors and digital forensic checks, and explain them in clear, accurate, beginner-friendly English without altering or inventing scores."""


class GeminiExplanationSchema(BaseModel):
    """Structured beginner-friendly investigation explanation returned by Gemini."""

    what_was_detected: str = Field(description="Plain-English summary of what detection models identified.")
    what_it_means: str = Field(description="Plain-English meaning of the detection and forensic findings.")
    why_it_matters: str = Field(description="Why these signals matter for authenticity evaluation.")
    confidence_explanation: str = Field(description="Plain-English explanation of confidence percentages.")
    important_evidence: List[str] = Field(description="Main supporting evidence items observed.")
    overall_assessment: str = Field(description="Synthesis of model predictions and forensic indicators.")
    limitations: List[str] = Field(description="Technical caveats and limitations grounded in results.")
    recommended_next_steps: List[str] = Field(description="Practical next verification steps.")
    suspicious_indicators_summary: Optional[str] = Field(default=None)
    forensic_findings_explanation: Optional[str] = Field(default=None)
    supporting_and_contradicting_findings: Optional[str] = Field(default=None)
    origin_attribution_explanation: Optional[str] = Field(default=None)
    editing_tool_explanation: Optional[str] = Field(default=None)
    provenance_and_c2pa_explanation: Optional[str] = Field(default=None)
    possibilities: List[PossibilityEvidenceItem] = Field(default_factory=list)
    final_assessment: Optional[str] = Field(default=None)
    overall_risk_level: Optional[str] = Field(default=None)


def build_gemini_technical_summary(analysis_result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract a faithful, compact technical summary of analysis or attribution outputs for Gemini."""
    if is_attribution_payload(analysis_result):
        return build_attribution_technical_summary(analysis_result)
    return build_groq_technical_summary(analysis_result)


def _load_visual_attachment(
    analysis_result: Dict[str, Any],
    artifact_dir: Optional[Path],
) -> Optional[Tuple[bytes, str]]:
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
        size = resolved.stat().st_size
        if size <= 0 or size > MAX_GEMINI_IMAGE_BYTES:
            return None
        guessed_mime, _ = mimetypes.guess_type(str(resolved))
        mime_type = guessed_mime if guessed_mime in {"image/png", "image/jpeg", "image/webp"} else "image/png"
        return resolved.read_bytes(), mime_type
    except (FileValidationError, OSError):
        return None


def _unavailable_gemini_response(model_name: str, reason: str, status: str = "unavailable") -> Dict[str, Any]:
    return {
        "status": status,
        "provider": "gemini",
        "model": model_name,
        "reason": reason,
        "generated_at": None,
        "what_was_detected": None,
        "what_it_means": None,
        "why_it_matters": None,
        "confidence_explanation": None,
        "suspicious_indicators_summary": None,
        "forensic_findings_explanation": None,
        "supporting_and_contradicting_findings": None,
        "origin_attribution_explanation": None,
        "editing_tool_explanation": None,
        "provenance_and_c2pa_explanation": None,
        "possibilities": [],
        "final_assessment": None,
        "overall_risk_level": None,
        "important_evidence": [],
        "overall_assessment": None,
        "limitations": [],
        "recommended_next_steps": [],
    }


def _default_gemini_client_factory(api_key: str, timeout_ms: int) -> Any:
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            headers={"User-Agent": "aistudio-build"},
            timeout=timeout_ms,
        ),
    )


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "503", "500", "timeout", "timed out", "temporarily unavailable", "connection"))


def explain_analysis_with_gemini(
    analysis_result: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client_factory: Optional[Callable[[str, int], Any]] = None,
    max_retries: int = 2,
    artifact_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate a Gemini explanation when GEMINI_API_KEY and google-genai SDK are available."""
    resolved_model = (model or get_gemini_model() or "gemini-4-hydrogen").strip()
    if resolved_model in PROHIBITED_DEPRECATED_MODELS:
        raise ValueError(
            f"Unsupported or deprecated Gemini model '{resolved_model}'. Use an active model such as 'gemini-4-hydrogen'."
        )

    resolved_key = (api_key if api_key is not None else get_gemini_api_key()).strip()
    if not resolved_key:
        return _unavailable_gemini_response(
            model_name=resolved_model,
            reason="GEMINI_API_KEY is not configured in backend environment variables.",
            status="unavailable",
        )

    if not analysis_result or "media_type" not in analysis_result:
        return _unavailable_gemini_response(
            model_name=resolved_model,
            reason="Valid analysis_result payload is required to generate a Gemini explanation.",
            status="failed",
        )

    try:
        from google.genai import types
    except ImportError:
        return _unavailable_gemini_response(
            model_name=resolved_model,
            reason="google-genai SDK is not installed in the backend environment.",
            status="unavailable",
        )

    attribution_mode = is_attribution_payload(analysis_result)
    technical_summary = build_gemini_technical_summary(analysis_result)
    visual_attachment = _load_visual_attachment(analysis_result, artifact_dir)

    if attribution_mode:
        prompt = build_attribution_gemini_prompt(technical_summary)
        active_system_instruction = ATTRIBUTION_SYSTEM_INSTRUCTION
    else:
        prompt = (
            "Analyze the attached media preview (if provided) together with the verified REALITYCHECK AI "
            "detection and forensic analysis JSON below in clear, beginner-friendly English without modifying "
            "any ML predictions:\n\n"
            f"{json.dumps(technical_summary, indent=2, default=str)}"
        )
        active_system_instruction = SYSTEM_INSTRUCTION

    if visual_attachment is not None:
        img_bytes, mime_type = visual_attachment
        contents: Any = [types.Part.from_bytes(data=img_bytes, mime_type=mime_type), prompt]
    else:
        contents = prompt

    config_kwargs: Dict[str, Any] = {
        "system_instruction": active_system_instruction,
        "response_mime_type": "application/json",
        "response_schema": GeminiExplanationSchema,
    }
    stripped_model = resolved_model.removeprefix("models/")
    thinking_level_enum = getattr(types, "ThinkingLevel", None)
    if (
        stripped_model.startswith(("gemini-3", "gemini-4"))
        and thinking_level_enum is not None
        and hasattr(types, "ThinkingConfig")
    ):
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level_enum.LOW)
    config = types.GenerateContentConfig(**config_kwargs)

    factory = client_factory or _default_gemini_client_factory
    client = factory(resolved_key, settings.gemini_timeout_ms)

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=resolved_model,
                contents=contents,
                config=config,
            )
            parsed_obj = getattr(response, "parsed", None)
            if isinstance(parsed_obj, GeminiExplanationSchema):
                data = parsed_obj.model_dump()
            elif isinstance(parsed_obj, dict):
                data = GeminiExplanationSchema(**parsed_obj).model_dump()
            else:
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise ValueError("Gemini returned an empty response body.")
                data = GeminiExplanationSchema(**json.loads(text)).model_dump()

            if attribution_mode:
                data = enforce_attribution_explanation_guardrails(data, analysis_result)

            return {
                "status": "completed",
                "provider": "gemini",
                "model": resolved_model,
                "reason": None,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                **data,
            }
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries and _is_transient_error(exc):
                time.sleep(0.5 * (2**attempt))
                continue
            break

    logger.warning("Gemini explanation error: %s", type(last_exc).__name__ if last_exc else "Unknown")
    return _unavailable_gemini_response(
        model_name=resolved_model,
        reason=f"Gemini explanation request failed ({type(last_exc).__name__ if last_exc else 'Error'}).",
        status="failed",
    )


def attach_gemini_explanation(
    analysis_result: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client_factory: Optional[Callable[[str, int], Any]] = None,
    artifact_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute and attach `gemini_investigation_explanation` to a completed result."""
    explanation = explain_analysis_with_gemini(
        analysis_result=analysis_result,
        api_key=api_key,
        model=model,
        client_factory=client_factory,
        artifact_dir=artifact_dir,
    )
    updated = dict(analysis_result)
    updated["gemini_investigation_explanation"] = explanation
    return updated
