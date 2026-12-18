"""Tests for Groq 3-Category Authenticity Assessment, Filename Sanitization, and Gemini Preservation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from app.services.gemini_explainer import explain_analysis_with_gemini
from app.services.groq_explainer import (
    ALLOWED_CLASSIFICATIONS,
    GroqExplanationSchema,
    attach_groq_explanation,
    build_groq_technical_summary,
    explain_analysis_with_groq,
)
from app.utils.file_validation import sanitize_filename


def _sample_image_result(
    *,
    ai_pred: str | None = "ai_generated",
    ai_conf: float | None = 0.87,
    ai_status: str = "completed",
    manip_pred: str | None = None,
    manip_conf: float | None = None,
    manip_status: str = "unavailable",
    ela_level: str = "elevated",
    noise_level: str = "low",
    jpeg_level: str = "moderate",
    exif_present: bool = False,
) -> Dict[str, Any]:
    return {
        "analysis_id": "img-101",
        "media_type": "image",
        "status": "completed",
        "processing_time_ms": 145.2,
        "file_information": {
            "filename": "street.jpg",
            "format": "JPEG",
            "width": 1024,
            "height": 768,
            "file_size_bytes": 240000,
        },
        "ai_detection": {
            "model": "EfficientNet-B0",
            "predicted_class": ai_pred,
            "confidence": ai_conf,
            "class_probabilities": (
                {ai_pred: ai_conf, "other": round(1.0 - ai_conf, 4)}
                if ai_pred and ai_conf is not None
                else None
            ),
            "status": ai_status,
            "reason": "weights_missing" if ai_status == "unavailable" else None,
        },
        "manipulation_detection": {
            "model": "Image Manipulation Classifier",
            "predicted_class": manip_pred,
            "confidence": manip_conf,
            "class_probabilities": (
                {manip_pred: manip_conf, "other": round(1.0 - manip_conf, 4)}
                if manip_pred and manip_conf is not None
                else None
            ),
            "status": manip_status,
            "reason": "weights_missing" if manip_status == "unavailable" else None,
        },
        "forensic_analysis": {
            "ela": {
                "status": "completed",
                "indicator_level": ela_level,
                "mean_error": 7.4 if ela_level != "low" else 1.8,
                "regional_variance_ratio": 2.4 if ela_level != "low" else 1.05,
            },
            "exif": {
                "status": "completed",
                "exif_present": exif_present,
                "camera_make": "Canon" if exif_present else None,
                "camera_model": "EOS R6" if exif_present else None,
                "software_hints_detected": ["Photoshop"] if manip_pred == "manipulated" else [],
            },
            "noise_analysis": {
                "status": "completed",
                "indicator_level": noise_level,
                "mean_residual": 1.2 if noise_level == "low" else 4.9,
            },
            "jpeg_analysis": {
                "status": "completed",
                "indicator_level": jpeg_level,
                "blockiness_8x8_ratio": 1.22,
            },
        },
        "explainability": {
            "gradcam_available": True,
            "unet_available": False,
            "target_model": "EfficientNet-B0",
        },
        "overall_assessment": {
            "label": "Automated summary",
            "explanation": "Combined ML and forensic check output.",
            "suspicious_indicator_present": ai_pred == "ai_generated" or manip_pred == "manipulated",
        },
        "limitations": ["Automated scores are investigative indicators only."],
    }


def _sample_audio_result() -> Dict[str, Any]:
    return {
        "analysis_id": "aud-202",
        "media_type": "audio",
        "status": "completed",
        "processing_time_ms": 310.0,
        "file_information": {"filename": "clip.mp3", "format": "MP3", "file_size_bytes": 80000},
        "audio_metadata": {"duration_seconds": 6.0, "sample_rate": 16000, "channels": 1},
        "waveform_points": [{"t": float(i), "min": -0.1, "max": 0.1, "rms": 0.05} for i in range(150)],
        "spectral_features": {"n_mfcc": 13, "spectral_centroid_hz": {"mean": 920.0}},
        "noise_analysis": {"status": "completed", "snr_estimate_db": 24.5, "indicator_level": "low"},
        "segments": [
            {"segment_index": 1, "start_seconds": 0.0, "end_seconds": 2.0, "indicator": "nominal"},
            {"segment_index": 2, "start_seconds": 2.0, "end_seconds": 4.0, "indicator": "elevated"},
        ],
        "synthetic_audio_detection": {
            "model": "Synthetic Audio Detector (Mel-CNN)",
            "status": "unavailable",
            "predicted_class": None,
            "confidence": None,
            "reason": "weights_missing",
        },
        "overall_assessment": {
            "label": "Acoustic profile analyzed (synthetic speech model unavailable)",
            "explanation": "Acoustic metrics computed without synthetic audio classifier weights.",
        },
        "limitations": ["Synthetic audio classifier unavailable."],
    }


def _fake_groq_client(completions_obj: Any) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions_obj))


def test_long_unicode_mp4_filename_preserves_extension() -> None:
    long_name = (
        "vidssave.com நிலா யாருக்கு_🌙 Sheru Bhai vs Tom 🍎 _ The Moon Auction Part 1"
        "#sherubhai #tamil #aivideo #viral #kids 480P.mp4"
    )
    sanitized = sanitize_filename(long_name, fallback="video.mp4")
    assert Path(sanitized).suffix.lower() == ".mp4"
    assert len(sanitized) <= 120


def test_missing_or_placeholder_api_key_returns_honest_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    res = explain_analysis_with_groq(_sample_image_result())
    assert res["status"] == "unavailable"
    assert res["classification"] is None
    assert res["reliability"] is None
    assert "GROQ_API_KEY" in res["reason"]

    monkeypatch.setenv("GROQ_API_KEY", "MY_GROQ_API_KEY")
    res_placeholder = explain_analysis_with_groq(_sample_image_result())
    assert res_placeholder["status"] == "unavailable"


def test_build_technical_summary_includes_forensics_and_gemini_context() -> None:
    audio_summary = build_groq_technical_summary(_sample_audio_result())
    assert "waveform_points" not in audio_summary
    assert audio_summary["synthetic_audio_detection"]["status"] == "unavailable"
    assert audio_summary["total_segments"] == 2
    assert audio_summary["elevated_segments_count"] == 1

    image_res = _sample_image_result(
        ai_pred="real",
        ai_conf=0.91,
        manip_pred="unmanipulated",
        manip_conf=0.88,
        manip_status="completed",
        ela_level="low",
        jpeg_level="low",
        exif_present=True,
    )
    gemini_ctx = {
        "status": "completed",
        "provider": "gemini",
        "model": "gemini-4-hydrogen",
        "what_was_detected": "Gemini noted natural sensor grain.",
        "overall_assessment": "Consistent with camera capture.",
    }
    img_summary = build_groq_technical_summary(image_res, gemini_explanation=gemini_ctx)
    assert img_summary["ai_detection"]["confidence_percent"] == 91.0
    assert img_summary["manipulation_detection"]["confidence_percent"] == 88.0
    assert "ela" in img_summary["forensic_analysis"]
    assert "exif" in img_summary["forensic_analysis"]
    assert "noise_analysis" in img_summary["forensic_analysis"]
    assert "compression_analysis" in img_summary["forensic_analysis"]
    assert img_summary["gemini_investigation_explanation"]["what_was_detected"] == "Gemini noted natural sensor grain."


@pytest.mark.parametrize(
    ("scenario_name", "result_payload", "expected_classification", "expected_reliability"),
    [
        (
            "real_image",
            _sample_image_result(
                ai_pred="real",
                ai_conf=0.93,
                manip_pred="unmanipulated",
                manip_conf=0.89,
                manip_status="completed",
                ela_level="low",
                noise_level="low",
                jpeg_level="low",
                exif_present=True,
            ),
            "REAL IMAGE",
            "High",
        ),
        (
            "ai_generated",
            _sample_image_result(
                ai_pred="ai_generated",
                ai_conf=0.92,
                manip_pred="unmanipulated",
                manip_conf=0.71,
                manip_status="completed",
                ela_level="elevated",
                noise_level="low",
                jpeg_level="low",
                exif_present=False,
            ),
            "AI-GENERATED IMAGE",
            "Medium",
        ),
        (
            "manipulated",
            _sample_image_result(
                ai_pred="real",
                ai_conf=0.76,
                manip_pred="manipulated",
                manip_conf=0.85,
                manip_status="completed",
                ela_level="elevated",
                noise_level="elevated",
                jpeg_level="moderate",
                exif_present=False,
            ),
            "MANIPULATED IMAGE",
            "Medium",
        ),
    ],
)
def test_three_authenticity_classification_categories(
    scenario_name: str,
    result_payload: Dict[str, Any],
    expected_classification: str,
    expected_reliability: str,
) -> None:
    captured_calls: List[Dict[str, Any]] = []
    schema_payload = GroqExplanationSchema(
        classification=expected_classification,
        reliability=expected_reliability,
        explanation=f"Assessment for {scenario_name} grounded strictly in model and forensic evidence.",
        evidence_ai_detection=f"AI model predicted {result_payload['ai_detection']['predicted_class']}.",
        evidence_manipulation_detection=f"Manipulation model predicted {result_payload['manipulation_detection']['predicted_class']}.",
        evidence_forensic_analysis="ELA, EXIF, noise, and compression findings evaluated.",
        contradicting_or_mixed_evidence="Mixed or supporting findings noted.",
        confidence_summary="AI confidence and manipulation confidence reported separately.",
        limitations=["Automated models are investigative indicators only."],
        recommended_next_steps=["Verify original capture metadata and inspect overlays."],
        overall_risk_level="Low" if expected_classification == "REAL IMAGE" else "High",
    )

    class ScenarioCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=schema_payload.model_dump_json())
                    )
                ]
            )

    res = explain_analysis_with_groq(
        result_payload,
        api_key="gsk_test_scenario_key",
        client_factory=lambda _k, _t: _fake_groq_client(ScenarioCompletions()),
        max_retries=0,
    )

    assert res["status"] == "completed"
    assert res["classification"] in ALLOWED_CLASSIFICATIONS
    assert res["classification"] == expected_classification
    assert res["classification"] != "INCONCLUSIVE"
    assert res["reliability"] in ("High", "Medium", "Low")
    assert res["explanation"].startswith(f"Assessment for {scenario_name}")
    assert "compression_analysis" in captured_calls[0]["messages"][1]["content"]


def test_conflicting_results_never_return_inconclusive_and_cap_reliability_low() -> None:
    conflicting_payload = _sample_image_result(
        ai_pred="real",
        ai_conf=0.54,
        manip_pred="manipulated",
        manip_conf=0.81,
        manip_status="completed",
        ela_level="elevated",
        noise_level="low",
        jpeg_level="low",
        exif_present=True,
    )
    # Even if a model response attempts to return INCONCLUSIVE + High reliability,
    # backend enforcement must resolve to one of the 3 allowed classes and downgrade reliability to Low.
    rogue_payload = GroqExplanationSchema(
        classification="INCONCLUSIVE",
        reliability="High",
        explanation="Models conflict; manipulation classifier and elevated ELA indicate editing.",
        evidence_ai_detection="AI model predicted real at 54%.",
        evidence_manipulation_detection="Manipulation model predicted manipulated at 81%.",
        evidence_forensic_analysis="ELA was elevated while EXIF metadata was present.",
        confidence_summary="AI: 54.0%, Manipulation: 81.0%.",
        limitations=["Conflicting signals between weak AI real prediction and manipulation prediction."],
        recommended_next_steps=["Inspect ELA and Grad-CAM overlays."],
    )

    class RogueCompletions:
        def create(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=rogue_payload.model_dump_json())
                    )
                ]
            )

    res = explain_analysis_with_groq(
        conflicting_payload,
        api_key="gsk_test_conflict",
        client_factory=lambda _k, _t: _fake_groq_client(RogueCompletions()),
        max_retries=0,
    )

    assert res["status"] == "completed"
    assert res["classification"] == "MANIPULATED IMAGE"
    assert res["classification"] != "INCONCLUSIVE"
    assert res["reliability"] == "Low"


def test_explain_analysis_retries_and_attach_populates_both_keys() -> None:
    captured_calls: List[Dict[str, Any]] = []
    sample_payload = GroqExplanationSchema(
        classification="AI-GENERATED IMAGE",
        reliability="Medium",
        explanation="The uploaded image shows characteristics associated with AI-generated content.",
        evidence_ai_detection="EfficientNet-B0 predicted ai_generated at 87.0% confidence.",
        evidence_manipulation_detection="Manipulation classifier unavailable (weights_missing).",
        evidence_forensic_analysis="ELA showed elevated variance (2.4); noise remained low.",
        confidence_summary="AI detection: 87.0%; Manipulation detection: unavailable.",
        limitations=["Manipulation classifier unavailable because weights are missing."],
        recommended_next_steps=["Inspect Grad-CAM and ELA maps and verify the original source."],
        overall_risk_level="High",
    )

    class FakeCompletions:
        def __init__(self) -> None:
            self.attempts = 0

        def create(self, **kwargs: Any) -> Any:
            self.attempts += 1
            captured_calls.append(kwargs)
            if self.attempts == 1:
                raise RuntimeError("503 Service temporarily unavailable")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=sample_payload.model_dump_json())
                    )
                ]
            )

    fake_completions = FakeCompletions()
    fake_client = _fake_groq_client(fake_completions)

    res = explain_analysis_with_groq(
        _sample_image_result(),
        api_key="gsk_secret_demo_key_123",
        client_factory=lambda _k, _t: fake_client,
        max_retries=2,
    )

    assert fake_completions.attempts == 2
    assert captured_calls[0]["model"] == "openai/gpt-oss-120b"
    assert res["status"] == "completed"
    assert res["classification"] == "AI-GENERATED IMAGE"
    assert res["reliability"] == "Medium"

    attached = attach_groq_explanation(
        _sample_audio_result(),
        api_key="gsk_secret_demo_key_123",
        client_factory=lambda _k, _t: fake_client,
    )
    assert attached["analysis_id"] == "aud-202"
    assert attached["groq_explanation"]["status"] == "completed"
    assert attached["gemini_explanation"]["status"] == "completed"


def test_gemini_integration_remains_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = explain_analysis_with_gemini(_sample_image_result())
    assert res["status"] == "unavailable"
    assert res["provider"] == "gemini"
    assert "GEMINI_API_KEY" in res["reason"]


def test_api_error_never_leaks_api_key() -> None:
    secret = "gsk_VerySecretKeyDoNotLeak"

    class FailingCompletions:
        def create(self, **_kwargs: Any) -> Any:
            raise RuntimeError(f"401 invalid_api_key for key {secret}")

    res = explain_analysis_with_groq(
        _sample_image_result(),
        api_key=secret,
        client_factory=lambda _k, _t: _fake_groq_client(FailingCompletions()),
        max_retries=0,
    )
    assert res["status"] == "failed"
    assert secret not in json.dumps(res)
    assert "invalid" in res["reason"].lower()


def test_timeout_and_network_error_classification() -> None:
    class TimeoutCompletions:
        def create(self, **_kwargs: Any) -> Any:
            raise TimeoutError("Request timed out after 25000ms")

    res_timeout = explain_analysis_with_groq(
        _sample_image_result(),
        api_key="gsk_test_timeout",
        client_factory=lambda _k, _t: _fake_groq_client(TimeoutCompletions()),
        max_retries=0,
    )
    assert res_timeout["status"] == "failed"
    assert "timed out" in res_timeout["reason"].lower()

    class NetworkCompletions:
        def create(self, **_kwargs: Any) -> Any:
            raise ConnectionError("Network unreachable")

    res_net = explain_analysis_with_groq(
        _sample_image_result(),
        api_key="gsk_test_net",
        client_factory=lambda _k, _t: _fake_groq_client(NetworkCompletions()),
        max_retries=0,
    )
    assert res_net["status"] == "failed"
    assert "network" in res_net["reason"].lower()
