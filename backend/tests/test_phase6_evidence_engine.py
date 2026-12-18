"""Phase 6 tests: Evidence Correlation Engine across Image, Video, and Audio."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.attribution.audio_attribution import analyze_audio_attribution
from app.attribution.evidence_engine import correlate_attribution_evidence
from app.attribution.image_attribution import analyze_image_attribution
from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
)
from app.attribution.video_attribution import analyze_video_attribution
from tests.test_phase2_image_attribution import _build_minimal_jpeg, _mock_existing_analysis
from tests.test_phase4_video_attribution import (
    _build_minimal_mp4_bytes,
    _mock_ffprobe,
    _mock_video_analysis,
)
from tests.test_phase5_audio_attribution import (
    _build_wav_with_info,
    _mock_audio_analysis,
    _mock_ffprobe_audio,
)


class TestPhase6EvidenceCorrelation(unittest.TestCase):
    """Verify Phase 6 Evidence Correlation Engine separates assessments and preserves ML outputs."""

    def test_image_ai_stripped_metadata_correlation_preserves_raw_scores(self) -> None:
        raw_jpeg = _build_minimal_jpeg()
        res = analyze_image_attribution(
            raw_jpeg,
            filename="chatgpt-midjourney-fake.jpg",
            existing_analysis=_mock_existing_analysis(
                ai_pred="ai_generated",
                ai_conf=0.931234,
                manip_pred="original",
                manip_conf=0.875,
            ),
        )
        corr = res["evidence_correlation"]
        self.assertEqual(corr["media_type"], "image")
        self.assertEqual(corr["overall_media_classification"], "AI-generated")

        ai_assess = corr["ai_generation_assessment"]
        self.assertTrue(ai_assess["detected"])
        self.assertTrue(ai_assess["ml_model_available"])
        self.assertAlmostEqual(ai_assess["ml_signals"]["ai_confidence"], 0.931234)
        self.assertAlmostEqual(ai_assess["ml_signals"]["manipulation_confidence"], 0.875)

        manip_assess = corr["media_manipulation_assessment"]
        self.assertFalse(manip_assess["detected"])

        tool_attr = corr["generation_tool_attribution"]
        self.assertEqual(tool_attr["tool"], "Unknown")
        self.assertEqual(tool_attr["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertFalse(tool_attr["verified"])

        editor_attr = corr["editing_application_attribution"]
        self.assertEqual(editor_attr["application"], "Unknown")
        self.assertEqual(editor_attr["status"], ATTRIBUTION_STATUS_UNKNOWN)

        self.assertTrue(
            any("stripped" in note.lower() for note in corr["cross_signal_notes"]),
            f"Expected metadata-stripping note, got {corr['cross_signal_notes']}",
        )

    def test_video_tampered_c2pa_correlation_flags_integrity_warning(self) -> None:
        def _tampered_c2pa(**_kwargs):
            return {
                "active_manifest": "urn:uuid:bad-video",
                "validation_status": [{"code": "assertion.dataHash.mismatch"}],
                "manifests": {
                    "urn:uuid:bad-video": {
                        "claim_generator": "OpenAI Sora",
                        "signature_info": {"issuer": "OpenAI"},
                        "assertions": [],
                    }
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            vpath = Path(tmp) / "clip.mp4"
            vpath.write_bytes(_build_minimal_mp4_bytes(include_c2pa=True))
            res = analyze_video_attribution(
                vpath,
                original_filename="clip.mp4",
                existing_analysis=_mock_video_analysis(
                    ai_pred="ai_generated",
                    ai_conf=0.88,
                    manip_pred="manipulated",
                    manip_conf=0.79,
                ),
                ffprobe_output=_mock_ffprobe(),
                c2pa_reader_factory=_tampered_c2pa,
            )

        corr = res["evidence_correlation"]
        self.assertEqual(corr["media_type"], "video")
        self.assertTrue(corr["media_manipulation_assessment"]["c2pa_integrity_warning"])
        self.assertFalse(corr["generation_tool_attribution"]["verified"])
        self.assertEqual(corr["generation_tool_attribution"]["tool"], "Unknown")
        self.assertTrue(
            any("failed validation" in note.lower() for note in corr["cross_signal_notes"])
        )

    def test_audio_unavailable_ml_with_editor_metadata_correlation(self) -> None:
        wav_bytes = _build_wav_with_info({"ISFT": "Adobe Audition 24.0"})
        with tempfile.TemporaryDirectory() as tmp:
            apath = Path(tmp) / "podcast.wav"
            apath.write_bytes(wav_bytes)
            res = analyze_audio_attribution(
                apath,
                original_filename="podcast.wav",
                existing_analysis=_mock_audio_analysis(),
                ffprobe_output=_mock_ffprobe_audio(codec="wav"),
            )

        corr = res["evidence_correlation"]
        self.assertEqual(corr["media_type"], "audio")
        self.assertFalse(corr["ai_generation_assessment"]["ml_model_available"])
        self.assertFalse(corr["ai_generation_assessment"]["detected"])
        self.assertEqual(corr["generation_tool_attribution"]["tool"], "Unknown")
        self.assertEqual(corr["generation_tool_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(corr["editing_application_attribution"]["application"], "Adobe Audition")
        self.assertEqual(
            corr["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
        )
        self.assertTrue(
            any("routine export" in note.lower() for note in corr["cross_signal_notes"])
        )

    def test_direct_correlation_cross_signal_discrepancy_real_ml_vs_verified_c2pa(self) -> None:
        corr = correlate_attribution_evidence(
            media_type="image",
            classification_info={
                "classification": "AI-generated",
                "is_ai_generated": True,
                "is_manipulated": False,
                "basis": "AI detector predicted 'real' (84.0%). Metadata DigitalSourceType indicates algorithmic media.",
            },
            ai_tool_attribution={
                "tool": "Adobe Firefly",
                "status": ATTRIBUTION_STATUS_VERIFIED,
                "evidence": ["Verified C2PA claim"],
                "candidates": [],
                "summary": "Verified C2PA provenance identifies Adobe Firefly.",
            },
            editing_app_attribution={
                "application": "Unknown",
                "status": ATTRIBUTION_STATUS_UNKNOWN,
                "evidence": [],
                "candidates": [],
                "summary": "Editing application could not be identified.",
                "caveat": "",
            },
            metadata={
                "exif_present": False,
                "xmp_present": True,
                "png_text_present": False,
                "digital_source_type": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            },
            c2pa_verification={"verified": True, "c2pa_present": True, "ai_generator": "Adobe Firefly"},
            provenance_analysis={
                "c2pa_verified": True,
                "c2pa_tampered_or_invalid": False,
                "digital_source_type": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            },
            ml_and_forensic_analysis={
                "ai_detection": {"status": "completed", "predicted_class": "real", "confidence": 0.84},
                "manipulation_detection": {"status": "completed", "predicted_class": "original", "confidence": 0.90},
                "forensic_analysis": {},
            },
        )
        self.assertEqual(corr["generation_tool_attribution"]["tool"], "Adobe Firefly")
        self.assertEqual(corr["generation_tool_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)
        self.assertAlmostEqual(corr["ai_generation_assessment"]["ml_signals"]["ai_confidence"], 0.84)
        self.assertTrue(
            any("below threshold" in note.lower() for note in corr["cross_signal_notes"])
        )


if __name__ == "__main__":
    unittest.main()
