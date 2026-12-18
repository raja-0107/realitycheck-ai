"""Phase 7 tests: Groq AI Explanation Integration for Media Origin & Tool Attribution."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.attribution.attribution_explainer import (
    DEFAULT_GROQ_MODEL,
    attach_attribution_groq_explanation,
    build_attribution_technical_summary,
    explain_attribution_with_groq,
)
from app.attribution.audio_attribution import analyze_audio_attribution
from app.attribution.image_attribution import analyze_image_attribution
from app.attribution.video_attribution import analyze_video_attribution
from tests.test_phase2_image_attribution import _build_minimal_jpeg, _mock_existing_analysis
from tests.test_phase3_c2pa_provenance import _valid_c2pa_reader_factory
from tests.test_phase4_video_attribution import (
    _build_minimal_mp4_bytes,
    _mock_ffprobe,
    _mock_video_analysis,
)
from tests.test_phase5_audio_attribution import (
    _build_id3v2_mp3,
    _mock_audio_analysis,
    _mock_ffprobe_audio,
)


def _fake_groq_client(
    payload: Dict[str, Any],
    *,
    fail_first: bool = False,
    not_found_model: str | None = None,
):
    captured_calls: List[Dict[str, Any]] = []
    state = {"attempts": 0}

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            state["attempts"] += 1
            captured_calls.append(kwargs)
            if not_found_model and kwargs.get("model") == not_found_model:
                raise RuntimeError(f"404 model_not_found: {not_found_model}")
            if fail_first and state["attempts"] == 1:
                raise RuntimeError("503 Service temporarily unavailable")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    return client, captured_calls, state


class TestPhase7GroqAttribution(unittest.TestCase):
    """Verify Phase 7 Groq API attribution explanations across Image, Video, Audio, and error cases."""

    def test_missing_api_key_returns_honest_unavailable(self) -> None:
        raw_jpeg = _build_minimal_jpeg()
        attr = analyze_image_attribution(
            raw_jpeg,
            filename="photo.jpg",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.89),
        )
        old_val = os.environ.pop("GROQ_API_KEY", None)
        try:
            res = explain_attribution_with_groq(attr, api_key="")
            self.assertEqual(res["status"], "unavailable")
            self.assertEqual(res["provider"], "groq")
            self.assertIsNone(res["origin_attribution_explanation"])
            self.assertIn("GROQ_API_KEY", res["reason"])
        finally:
            if old_val is not None:
                os.environ["GROQ_API_KEY"] = old_val

    def test_404_model_falls_back_to_next_groq_model(self) -> None:
        raw_jpeg = _build_minimal_jpeg()
        attr = analyze_image_attribution(
            raw_jpeg,
            filename="photo.jpg",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.89),
        )
        client, calls, _ = _fake_groq_client(
            {
                "what_was_detected": "AI-generated image detected.",
                "what_it_means": "ML detector flagged synthetic patterns.",
                "why_it_matters": "Helps evaluate media authenticity.",
                "confidence_explanation": "89.0% AI confidence.",
                "origin_attribution_explanation": "No generation tool metadata found.",
                "editing_tool_explanation": "No editing software metadata found.",
                "provenance_and_c2pa_explanation": "No C2PA credentials found.",
                "important_evidence": ["ML classifier prediction"],
                "overall_assessment": "Likely AI-generated without metadata provenance.",
                "limitations": ["Stripped metadata cannot identify the generator."],
                "recommended_next_steps": ["Verify original upload source."],
                "overall_risk_level": "High",
            },
            not_found_model=DEFAULT_GROQ_MODEL,
        )
        res = explain_attribution_with_groq(
            attr,
            api_key="gsk_fake_test_key_fallback",
            client_factory=lambda _k, _t: client,
            max_retries=0,
        )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["provider"], "groq")
        self.assertEqual(calls[0]["model"], DEFAULT_GROQ_MODEL)
        self.assertNotEqual(res["model"], DEFAULT_GROQ_MODEL)

    def test_image_verified_c2pa_groq_explanation_and_retry(self) -> None:
        raw_jpeg = _build_minimal_jpeg(include_c2pa_app11=True)
        expected_payload = {
            "what_was_detected": "AI-generated and edited image detected with verified Content Credentials.",
            "what_it_means": "Verified C2PA records show ChatGPT / OpenAI creation followed by Adobe Photoshop editing.",
            "why_it_matters": "Cryptographic Content Credentials establish tool provenance unlike editable EXIF fields.",
            "confidence_explanation": "AI model confidence is 94.0%; C2PA signature verification succeeded.",
            "origin_attribution_explanation": "ChatGPT / OpenAI is VERIFIED via C2PA Content Credentials.",
            "editing_tool_explanation": "Adobe Photoshop is VERIFIED in C2PA edit history.",
            "provenance_and_c2pa_explanation": "C2PA digital signature passed validation.",
            "important_evidence": [
                "Verified C2PA claim_generator: ChatGPT / GPT-4o",
                "Verified C2PA edit action: Adobe Photoshop 26.0",
            ],
            "overall_assessment": "AI-generated and edited with verified provenance.",
            "limitations": ["C2PA records declared history and does not assess editorial intent."],
            "recommended_next_steps": ["Review C2PA signer details alongside Grad-CAM highlights."],
            "overall_risk_level": "High",
        }
        client, calls, state = _fake_groq_client(expected_payload, fail_first=True)

        result = analyze_image_attribution(
            raw_jpeg,
            filename="verified.jpg",
            existing_analysis=_mock_existing_analysis(
                ai_pred="ai_generated",
                ai_conf=0.94,
                manip_pred="manipulated",
                manip_conf=0.81,
            ),
            c2pa_reader_factory=_valid_c2pa_reader_factory,
            include_groq=True,
            groq_api_key="gsk_fake_test_key_001",
            groq_client_factory=lambda _k, _t: client,
        )

        self.assertEqual(state["attempts"], 2)
        self.assertEqual(calls[0]["model"], DEFAULT_GROQ_MODEL)
        user_prompt = calls[0]["messages"][1]["content"]
        self.assertIn("VERIFIED", user_prompt)
        self.assertIn("ChatGPT / OpenAI", user_prompt)

        expl = result["groq_attribution_explanation"]
        self.assertEqual(expl["status"], "completed")
        self.assertEqual(expl["provider"], "groq")
        self.assertIn("ChatGPT / OpenAI", expl["origin_attribution_explanation"])
        self.assertIn("Adobe Photoshop", expl["editing_tool_explanation"])

    def test_unknown_tool_guardrail_and_video_audio_summaries(self) -> None:
        # 1. Video with UNKNOWN tool & editor enforces explicit UNKNOWN note
        with tempfile.TemporaryDirectory() as tmp:
            vpath = Path(tmp) / "sora-runway-fake.mp4"
            vpath.write_bytes(_build_minimal_mp4_bytes())
            video_attr = analyze_video_attribution(
                vpath,
                original_filename="sora-runway-fake.mp4",
                existing_analysis=_mock_video_analysis(ai_pred="ai_generated", ai_conf=0.91),
                ffprobe_output=_mock_ffprobe(),
            )
        summary_vid = build_attribution_technical_summary(video_attr)
        self.assertEqual(summary_vid["ai_generation_attribution"]["status"], "UNKNOWN")
        self.assertEqual(summary_vid["editing_application_attribution"]["status"], "UNKNOWN")

        client, _calls, _ = _fake_groq_client(
            {
                "what_was_detected": "Video classified as AI-generated across sampled frames.",
                "what_it_means": "Exact generation platform could not be confirmed from metadata or C2PA.",
                "why_it_matters": "Re-encoded videos frequently strip original provenance containers.",
                "confidence_explanation": "4 of 4 sampled frames flagged AI-generated.",
                "origin_attribution_explanation": "No Sora, Veo, Runway, Kling, Pika, or Luma evidence was found.",
                "editing_tool_explanation": "No video editor metadata was present.",
                "provenance_and_c2pa_explanation": "No C2PA Content Credentials detected.",
                "important_evidence": ["Missing XMP and C2PA"],
                "overall_assessment": "AI-generated video with unknown generation tool.",
                "limitations": ["Re-encoding removes container metadata."],
                "recommended_next_steps": ["Obtain original unedited source file."],
                "overall_risk_level": "High",
            }
        )
        explained = attach_attribution_groq_explanation(
            video_attr,
            api_key="gsk_fake_test_key_002",
            client_factory=lambda _k, _t: client,
        )
        expl_vid = explained["groq_attribution_explanation"]
        self.assertEqual(expl_vid["status"], "completed")
        self.assertEqual(expl_vid["provider"], "groq")
        self.assertIn("UNKNOWN", expl_vid["origin_attribution_explanation"])
        self.assertIn("UNKNOWN", expl_vid["editing_tool_explanation"])

        # 2. Audio technical summary drops bulky waveform arrays & preserves ID3 + unavailable ML honesty
        with tempfile.TemporaryDirectory() as tmp:
            apath = Path(tmp) / "voice.mp3"
            apath.write_bytes(_build_id3v2_mp3({"TENC": "ElevenLabs Voice", "TSSE": "Audacity 3.6"}))
            audio_res = _mock_audio_analysis()
            audio_res["waveform_points"] = [{"t": i, "rms": 0.1} for i in range(200)]
            audio_attr = analyze_audio_attribution(
                apath,
                original_filename="voice.mp3",
                existing_analysis=audio_res,
                ffprobe_output=_mock_ffprobe_audio(codec="mp3"),
            )
        summary_aud = build_attribution_technical_summary(audio_attr)
        self.assertNotIn("waveform_points", summary_aud["ml_and_forensic_analysis"])
        self.assertEqual(summary_aud["ai_generation_attribution"]["tool"], "ElevenLabs")
        self.assertEqual(summary_aud["editing_application_attribution"]["application"], "Audacity")
        self.assertEqual(
            summary_aud["ml_and_forensic_analysis"]["synthetic_audio_detection"]["status"],
            "unavailable",
        )

    def test_error_response_never_leaks_api_key(self) -> None:
        raw_jpeg = _build_minimal_jpeg()
        attr = analyze_image_attribution(
            raw_jpeg,
            filename="photo.jpg",
            existing_analysis=_mock_existing_analysis(),
        )
        secret = "gsk_SuperSecretGroqKeyDoNotLeak"

        class _FailingCompletions:
            def create(self, **_kwargs: Any) -> Any:
                raise RuntimeError(f"403 PERMISSION_DENIED for key {secret}")

        res = explain_attribution_with_groq(
            attr,
            api_key=secret,
            client_factory=lambda _k, _t: SimpleNamespace(
                chat=SimpleNamespace(completions=_FailingCompletions())
            ),
            max_retries=0,
        )
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["provider"], "groq")
        self.assertNotIn(secret, json.dumps(res))


if __name__ == "__main__":
    unittest.main()
