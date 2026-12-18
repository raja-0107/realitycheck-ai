"""Media Origin & Tool Attribution Plain-English Explanation via Groq API.

Prepares compact, lossless Media Origin & Tool Attribution summaries for Groq,
builds grounded prompts in plain English, validates outputs against known evidence
levels (VERIFIED / METADATA MATCH / POSSIBLE MATCH / UNKNOWN), and prevents
hallucinated tool names or fabricated confidence scores.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.attribution.tool_database import ATTRIBUTION_STATUS_UNKNOWN
from app.core.config import get_groq_api_key, get_groq_model, get_groq_timeout_ms

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODELS: Tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

ATTRIBUTION_SYSTEM_INSTRUCTION = """You are a senior digital media forensics communicator inside REALITYCHECK AI.
Explain the provided Media Origin & Tool Attribution findings in clear, beginner-friendly English.

STRICT ACCURACY & ANTI-HALLUCINATION RULES:
1. Clearly separate:
   (a) Media classification (Real / Human-created, AI-generated, Manipulated, or AI-generated and manipulated),
   (b) AI generation tool attribution (and its evidence level),
   (c) Editing application attribution (and its evidence level).
2. Explain what the evidence status means in plain language:
   - VERIFIED: Cryptographically verified Content Credentials (C2PA) support the tool identity.
   - METADATA MATCH: Self-declared metadata (EXIF, XMP, PNG text, ID3, RIFF, Vorbis, or container tags) matched the tool, which is informative but not independently cryptographically signed.
   - POSSIBLE MATCH: Weak or partial metadata indicators were found without confirmation.
   - UNKNOWN: Insufficient evidence exists to name a tool.
3. NEVER guess, speculate, or invent an AI generation tool (e.g., ChatGPT, Gemini, Midjourney, Sora, ElevenLabs) or editing app (e.g., Photoshop, CapCut, Audacity) when the attribution status is UNKNOWN. State plainly why it could not be verified (for example, stripped or absent metadata and no C2PA credentials).
4. NEVER fabricate new percentages or modify existing ML detection scores. Cite only scores/statuses present in the JSON, and state plainly if an audio/video/manipulation model was unavailable.
5. Explain what EXIF/XMP/ID3/container metadata and C2PA provenance showed, including any tampered/invalid C2PA warnings."""

REQUIRED_EXPLANATION_KEYS = (
    "what_was_detected",
    "what_it_means",
    "why_it_matters",
    "confidence_explanation",
    "origin_attribution_explanation",
    "editing_tool_explanation",
    "provenance_and_c2pa_explanation",
    "important_evidence",
    "overall_assessment",
    "limitations",
    "recommended_next_steps",
)


def is_attribution_payload(payload: Optional[Dict[str, Any]]) -> bool:
    """Return True when payload comes from the Media Origin & Tool Attribution pipeline."""
    if not isinstance(payload, dict):
        return False
    return bool(
        "ai_generation_attribution" in payload
        and "editing_application_attribution" in payload
        and "c2pa_verification" in payload
    )


def _compact_metadata_for_llm(meta: Dict[str, Any], media_type: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "digital_source_type": meta.get("digital_source_type"),
        "xmp_present": bool(meta.get("xmp_present")),
        "xmp_summary": meta.get("xmp_summary") if meta.get("xmp_present") else None,
        "exiftool_used": bool(meta.get("exiftool_used")),
    }
    if media_type == "image":
        out["exif_present"] = bool(meta.get("exif_present"))
        out["exif_fields"] = meta.get("exif_fields") or {}
        out["gps_present"] = bool(meta.get("gps_present"))
        out["png_text_present"] = bool(meta.get("png_text_present"))
        png_chunks = meta.get("png_text_chunks") or {}
        out["png_text_preview"] = {
            str(k): str(v)[:300] for k, v in list(png_chunks.items())[:8]
        }
        out["iptc_present"] = bool(meta.get("iptc_present"))
    elif media_type == "video":
        out["container_format"] = meta.get("container_format")
        out["format_tags"] = meta.get("format_tags") or {}
        out["video_stream"] = meta.get("video_stream") or {}
        out["audio_stream"] = meta.get("audio_stream") or {}
    elif media_type == "audio":
        out["container_format"] = meta.get("container_format")
        out["id3_present"] = bool(meta.get("id3_present"))
        out["id3_tags"] = meta.get("id3_tags") or {}
        out["riff_tags"] = meta.get("riff_tags") or {}
        out["vorbis_tags"] = meta.get("vorbis_tags") or {}
        out["format_tags"] = meta.get("format_tags") or {}
        out["audio_stream"] = meta.get("audio_stream") or {}
    return out


def _compact_ml_for_llm(ml_block: Dict[str, Any], media_type: str) -> Dict[str, Any]:
    if not isinstance(ml_block, dict):
        return {}
    if media_type == "image":
        return {
            "ai_detection": ml_block.get("ai_detection"),
            "manipulation_detection": ml_block.get("manipulation_detection"),
            "forensic_summary": {
                "ela_indicator": ((ml_block.get("forensic_analysis") or {}).get("ela") or {}).get("indicator_level"),
                "noise_indicator": ((ml_block.get("forensic_analysis") or {}).get("noise_analysis") or {}).get("indicator_level"),
                "jpeg_indicator": ((ml_block.get("forensic_analysis") or {}).get("jpeg_analysis") or {}).get("indicator_level"),
            },
            "overall_assessment": ml_block.get("overall_assessment"),
        }
    if media_type == "video":
        frames = ml_block.get("frame_results") or []
        return {
            "analysis_summary": ml_block.get("analysis_summary"),
            "overall_assessment": ml_block.get("overall_assessment"),
            "sampled_frames_count": len(frames),
            "limitations": ml_block.get("limitations") or [],
        }
    if media_type == "audio":
        return {
            "synthetic_audio_detection": ml_block.get("synthetic_audio_detection"),
            "synthetic_speech_detection": ml_block.get("synthetic_speech_detection"),
            "noise_analysis": ml_block.get("noise_analysis"),
            "spectral_features": ml_block.get("spectral_features"),
            "segments_count": len(ml_block.get("segments") or []),
            "overall_assessment": ml_block.get("overall_assessment"),
            "limitations": ml_block.get("limitations") or [],
        }
    return {}


def build_attribution_technical_summary(attribution_result: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact, faithful attribution summary suitable for Groq API prompts."""
    media_type = str(attribution_result.get("media_type") or "unknown").lower()
    c2pa = attribution_result.get("c2pa_verification") or {}
    prov = attribution_result.get("provenance_analysis") or {}
    ai_attr = attribution_result.get("ai_generation_attribution") or {}
    ed_attr = attribution_result.get("editing_application_attribution") or {}

    return {
        "investigation_id": attribution_result.get("investigation_id"),
        "media_type": media_type,
        "sha256": attribution_result.get("sha256"),
        "file_information": attribution_result.get("file_information"),
        "media_classification": attribution_result.get("media_classification"),
        "ai_generation_attribution": {
            "tool": ai_attr.get("tool"),
            "status": ai_attr.get("status"),
            "evidence": ai_attr.get("evidence") or [],
            "summary": ai_attr.get("summary"),
        },
        "editing_application_attribution": {
            "application": ed_attr.get("application"),
            "status": ed_attr.get("status"),
            "evidence": ed_attr.get("evidence") or [],
            "summary": ed_attr.get("summary"),
            "caveat": ed_attr.get("caveat"),
        },
        "metadata_investigation": _compact_metadata_for_llm(
            attribution_result.get("metadata_investigation") or {}, media_type
        ),
        "c2pa_verification": {
            "status": c2pa.get("status"),
            "verified": c2pa.get("verified"),
            "c2pa_present": c2pa.get("c2pa_present"),
            "claim_generator": c2pa.get("claim_generator"),
            "signing_issuer": c2pa.get("signing_issuer"),
            "actions": c2pa.get("actions") or [],
            "digital_source_type": c2pa.get("digital_source_type"),
            "validation_errors": c2pa.get("validation_errors") or [],
            "summary": c2pa.get("summary"),
        },
        "provenance_analysis": {
            "provenance_status": prov.get("provenance_status"),
            "c2pa_tampered_or_invalid": prov.get("c2pa_tampered_or_invalid"),
            "provenance_findings": prov.get("provenance_findings") or [],
            "caveats": prov.get("caveats") or [],
        },
        "evidence_correlation": attribution_result.get("evidence_correlation"),
        "ml_and_forensic_analysis": _compact_ml_for_llm(
            attribution_result.get("ml_and_forensic_analysis") or {}, media_type
        ),
        "forensic_findings": attribution_result.get("forensic_findings") or [],
    }


def build_attribution_prompt(technical_summary: Dict[str, Any]) -> str:
    """Build the user prompt instructing Groq to explain attribution strictly from evidence."""
    return (
        "Explain the verified REALITYCHECK AI Media Origin & Tool Attribution report below in clear, "
        "beginner-friendly English.\n"
        "You MUST cover:\n"
        "1. Whether the media appears real/human-created, AI-generated, manipulated, or both.\n"
        "2. Which AI generation tool and which editing application were found (ONLY if status is "
        "VERIFIED, METADATA MATCH, or POSSIBLE MATCH).\n"
        "3. What the status label (VERIFIED, METADATA MATCH, POSSIBLE MATCH, or UNKNOWN) means.\n"
        "4. What EXIF/XMP/ID3/container metadata and C2PA Content Credentials showed.\n"
        "5. Why exact tool attribution cannot be confirmed when evidence is missing or stripped.\n"
        "Return valid JSON only with keys: what_was_detected, what_it_means, why_it_matters, "
        "confidence_explanation, origin_attribution_explanation, editing_tool_explanation, "
        "provenance_and_c2pa_explanation, important_evidence (list), overall_assessment, "
        "limitations (list), recommended_next_steps (list), overall_risk_level (Low|Medium|High).\n\n"
        f"{json.dumps(technical_summary, indent=2, default=str)}"
    )


build_attribution_gemini_prompt = build_attribution_prompt


def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Groq returned non-JSON attribution explanation output.")


def enforce_attribution_explanation_guardrails(
    parsed_data: Dict[str, Any],
    attribution_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Ensure LLM prose never contradicts UNKNOWN status or invents unverified attribution."""
    out = dict(parsed_data)
    ai_attr = attribution_result.get("ai_generation_attribution") or {}
    ed_attr = attribution_result.get("editing_application_attribution") or {}
    cls_info = attribution_result.get("media_classification") or {}

    ai_status = str(ai_attr.get("status") or ATTRIBUTION_STATUS_UNKNOWN)
    ed_status = str(ed_attr.get("status") or ATTRIBUTION_STATUS_UNKNOWN)

    if not out.get("origin_attribution_explanation"):
        out["origin_attribution_explanation"] = ai_attr.get("summary") or (
            "AI generation tool identity is UNKNOWN due to insufficient metadata or verified provenance."
        )
    if ai_status == ATTRIBUTION_STATUS_UNKNOWN:
        out["origin_attribution_explanation"] = (
            f"{out['origin_attribution_explanation']} "
            "(Verified attribution status: UNKNOWN — no specific generation platform was confirmed.)"
        ).strip()

    if not out.get("editing_tool_explanation"):
        out["editing_tool_explanation"] = ed_attr.get("summary") or (
            "Editing application identity is UNKNOWN from the available evidence."
        )
    if ed_status == ATTRIBUTION_STATUS_UNKNOWN:
        out["editing_tool_explanation"] = (
            f"{out['editing_tool_explanation']} "
            "(Verified editor status: UNKNOWN — metadata does not identify a specific editor.)"
        ).strip()

    if not out.get("provenance_and_c2pa_explanation"):
        c2pa_summary = (attribution_result.get("c2pa_verification") or {}).get("summary")
        out["provenance_and_c2pa_explanation"] = (
            c2pa_summary or "No C2PA Content Credentials were confirmed in this file."
        )

    for list_key in ("important_evidence", "limitations", "recommended_next_steps"):
        val = out.get(list_key)
        if not isinstance(val, list):
            out[list_key] = [str(val)] if val else []

    if not out.get("what_was_detected"):
        out["what_was_detected"] = (
            f"Classification: {cls_info.get('classification', 'Analyzed')}. "
            f"AI tool status: {ai_status}; Editing app status: {ed_status}."
        )
    if not out.get("what_it_means"):
        out["what_it_means"] = out["origin_attribution_explanation"]
    if not out.get("why_it_matters"):
        out["why_it_matters"] = out["provenance_and_c2pa_explanation"]
    if not out.get("confidence_explanation"):
        out["confidence_explanation"] = (
            cls_info.get("basis")
            or "Model and metadata indicators are reported separately without fabricating scores."
        )
    if not out.get("overall_assessment"):
        out["overall_assessment"] = out["what_was_detected"]

    if not out.get("overall_risk_level"):
        out["overall_risk_level"] = (
            "High"
            if (cls_info.get("is_ai_generated") or cls_info.get("is_manipulated"))
            else "Low"
        )
    return out


def _unavailable_attribution_groq_response(
    model_name: str,
    reason: str,
    status: str = "unavailable",
) -> Dict[str, Any]:
    return {
        "status": status,
        "provider": "groq",
        "model": model_name,
        "reason": reason,
        "generated_at": None,
        "what_was_detected": None,
        "what_it_means": None,
        "why_it_matters": None,
        "confidence_explanation": None,
        "origin_attribution_explanation": None,
        "editing_tool_explanation": None,
        "provenance_and_c2pa_explanation": None,
        "important_evidence": [],
        "overall_assessment": None,
        "limitations": [],
        "recommended_next_steps": [],
        "overall_risk_level": None,
    }


class _HttpxAttributionCompletions:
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


class _HttpxAttributionGroqClient:
    def __init__(self, api_key: str, timeout_ms: int) -> None:
        timeout_sec = max(5.0, float(timeout_ms) / 1000.0)
        self.chat = SimpleNamespace(
            completions=_HttpxAttributionCompletions(api_key, timeout_sec)
        )


def _default_groq_client_factory(api_key: str, timeout_ms: int) -> Any:
    try:
        from groq import Groq

        return Groq(
            api_key=api_key,
            timeout=max(5.0, float(timeout_ms) / 1000.0),
        )
    except ImportError:
        return _HttpxAttributionGroqClient(api_key=api_key, timeout_ms=timeout_ms)


def _sanitize_groq_error(exc: Exception, api_key: str, model_name: str = "") -> str:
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
    if "timeout" in lowered or "timed out" in lowered or isinstance(exc, TimeoutError):
        return "Groq API request timed out before receiving a response. Please retry."
    return f"Groq attribution explanation failed ({type(exc).__name__})."


def explain_attribution_with_groq(
    attribution_result: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client_factory: Optional[Callable[[str, int], Any]] = None,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Generate a grounded Groq explanation for an Image, Video, or Audio attribution report."""
    explicit_model = model is not None
    resolved_model = (model or get_groq_model() or DEFAULT_GROQ_MODEL).strip()

    resolved_key = (api_key if api_key is not None else get_groq_api_key()).strip()
    if not resolved_key:
        return _unavailable_attribution_groq_response(
            model_name=resolved_model,
            reason="GROQ_API_KEY is not configured in backend environment variables.",
            status="unavailable",
        )

    if not is_attribution_payload(attribution_result):
        return _unavailable_attribution_groq_response(
            model_name=resolved_model,
            reason="Valid attribution investigation payload is required.",
            status="failed",
        )

    technical_summary = build_attribution_technical_summary(attribution_result)
    prompt = build_attribution_prompt(technical_summary)
    messages = [
        {"role": "system", "content": ATTRIBUTION_SYSTEM_INSTRUCTION},
        {"role": "user", "content": prompt},
    ]

    factory = client_factory or _default_groq_client_factory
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
        for attempt in range(max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=candidate_model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                )
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, dict):
                    raw_dict = parsed
                elif hasattr(parsed, "model_dump"):
                    raw_dict = parsed.model_dump()
                else:
                    choices = getattr(response, "choices", None) or []
                    msg = getattr(choices[0], "message", None) if choices else None
                    raw_content = (getattr(msg, "content", None) or "").strip()
                    if not raw_content:
                        raise ValueError("Groq returned an empty attribution explanation.")
                    raw_dict = _extract_json_dict(raw_content)

                guarded = enforce_attribution_explanation_guardrails(raw_dict, attribution_result)
                return {
                    "status": "completed",
                    "provider": "groq",
                    "model": candidate_model,
                    "reason": None,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    **guarded,
                }
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_transient = any(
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
                    )
                )
                if attempt < max_retries and is_transient:
                    time.sleep(0.5 * (2**attempt))
                    continue
                break

        lowered = str(last_exc or "").lower()
        is_not_found = "404" in lowered or "model_not_found" in lowered or "does not exist" in lowered
        if last_exc and is_not_found and model_idx + 1 < len(candidate_models):
            continue
        break

    logger.warning(
        "Groq attribution explanation error: %s",
        type(last_exc).__name__ if last_exc else "Unknown",
    )
    return _unavailable_attribution_groq_response(
        model_name=active_model,
        reason=_sanitize_groq_error(
            last_exc or RuntimeError("Unknown error"),
            resolved_key,
            model_name=active_model,
        ),
        status="failed",
    )


def attach_attribution_groq_explanation(
    attribution_result: Dict[str, Any],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client_factory: Optional[Callable[[str, int], Any]] = None,
) -> Dict[str, Any]:
    """Attach `groq_attribution_explanation` cleanly to an attribution investigation result."""
    explanation = explain_attribution_with_groq(
        attribution_result=attribution_result,
        api_key=api_key,
        model=model,
        client_factory=client_factory,
    )
    updated = dict(attribution_result)
    updated["groq_attribution_explanation"] = explanation
    return updated


# Compatibility aliases routing any legacy helper callers strictly to Groq API
explain_attribution_with_gemini = explain_attribution_with_groq
attach_attribution_gemini_explanation = attach_attribution_groq_explanation
