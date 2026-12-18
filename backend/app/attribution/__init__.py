"""REALITYCHECK AI — Media Origin & Tool Attribution Intelligence package."""

from __future__ import annotations

from app.attribution.attribution_explainer import (
    attach_attribution_gemini_explanation,
    attach_attribution_groq_explanation,
    build_attribution_technical_summary,
    explain_attribution_with_gemini,
    explain_attribution_with_groq,
)
from app.attribution.attribution_report import (
    AttributionReportError,
    build_attribution_report_data,
    generate_attribution_pdf,
)
from app.attribution.audio_attribution import analyze_audio_attribution
from app.attribution.c2pa_verifier import verify_c2pa_credentials
from app.attribution.evidence_engine import correlate_attribution_evidence
from app.attribution.image_attribution import analyze_image_attribution
from app.attribution.metadata_extractor import (
    extract_audio_metadata_attribution,
    extract_image_metadata,
    extract_media_metadata,
    extract_video_metadata_attribution,
)
from app.attribution.origin_predictor import build_origin_attribution_summary
from app.attribution.provenance_analyzer import analyze_provenance
from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_HEURISTIC,
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_POSSIBLE_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
    AI_GENERATION_TOOLS,
    EDITING_APPLICATIONS,
)
from app.attribution.video_attribution import analyze_video_attribution

__all__ = [
    "AI_GENERATION_TOOLS",
    "ATTRIBUTION_STATUS_HEURISTIC",
    "ATTRIBUTION_STATUS_METADATA_MATCH",
    "ATTRIBUTION_STATUS_POSSIBLE_MATCH",
    "ATTRIBUTION_STATUS_UNKNOWN",
    "ATTRIBUTION_STATUS_VERIFIED",
    "AttributionReportError",
    "EDITING_APPLICATIONS",
    "analyze_audio_attribution",
    "analyze_image_attribution",
    "analyze_provenance",
    "analyze_video_attribution",
    "build_origin_attribution_summary",
    "attach_attribution_gemini_explanation",
    "attach_attribution_groq_explanation",
    "build_attribution_report_data",
    "build_attribution_technical_summary",
    "correlate_attribution_evidence",
    "explain_attribution_with_gemini",
    "explain_attribution_with_groq",
    "extract_audio_metadata_attribution",
    "extract_image_metadata",
    "extract_media_metadata",
    "extract_video_metadata_attribution",
    "generate_attribution_pdf",
    "verify_c2pa_credentials",
]
