"""Backend service orchestrators for model lifecycle, image analysis, and aggregation."""

from app.services.evidence_aggregator import aggregate_image_evidence
from app.services.gemini_explainer import (
    attach_gemini_explanation,
    build_gemini_technical_summary,
    explain_analysis_with_gemini,
)
from app.services.groq_explainer import (
    attach_groq_explanation,
    build_groq_technical_summary,
    explain_analysis_with_groq,
)
from app.services.image_pipeline import analyze_image_bytes, analyze_rgb_frame
from app.services.job_manager import VideoJobManager
from app.services.model_registry import ModelRegistry, get_model_registry

__all__ = [
    "ModelRegistry",
    "VideoJobManager",
    "aggregate_image_evidence",
    "analyze_image_bytes",
    "analyze_rgb_frame",
    "attach_gemini_explanation",
    "attach_groq_explanation",
    "build_gemini_technical_summary",
    "build_groq_technical_summary",
    "explain_analysis_with_gemini",
    "explain_analysis_with_groq",
    "get_model_registry",
]
