"""Phase 5 integration tests: ModelRegistry, EvidenceAggregator, and Unified Image Pipeline."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.image_analysis.efficientnet_detector import build_efficientnet_b0_model
from app.image_analysis.manipulation_detector import build_manipulation_classifier_model
from app.image_analysis.unet_localizer import build_unet_localization_model
from app.services.evidence_aggregator import (
    ASSESSMENT_INCOMPLETE,
    ASSESSMENT_MULTIPLE,
    aggregate_image_evidence,
)
from app.services.image_pipeline import analyze_image_bytes, analyze_rgb_frame
from app.services.model_registry import ModelRegistry
from app.utils.file_validation import FileValidationError


def _make_jpeg_bytes(width: int = 128, height: int = 128) -> bytes:
    rng = np.random.default_rng(11)
    arr = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestPhase5UnifiedPipeline(unittest.TestCase):
    """Verify Phase 5 unified image analysis integration and honest evidence aggregation."""

    def test_pipeline_runs_gracefully_when_model_weights_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            registry = ModelRegistry(
                efficientnet_dir=base / "eff",
                manipulation_dir=base / "manip",
                unet_dir=base / "unet",
            )
            registry.load_all()
            artifact_dir = base / "artifacts"

            result = analyze_image_bytes(
                _make_jpeg_bytes(),
                filename="test_sample.jpg",
                registry=registry,
                artifact_dir=artifact_dir,
                analysis_id="test-img-001",
            )

            self.assertEqual(result["analysis_id"], "test-img-001")
            self.assertEqual(result["media_type"], "image")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["ai_detection"]["status"], "unavailable")
            self.assertEqual(result["manipulation_detection"]["status"], "unavailable")
            self.assertFalse(result["explainability"]["unet_available"])
            self.assertEqual(result["forensic_analysis"]["ela"]["status"], "completed")
            self.assertEqual(result["forensic_analysis"]["exif"]["status"], "completed")
            self.assertEqual(result["forensic_analysis"]["noise_analysis"]["status"], "completed")
            self.assertEqual(result["forensic_analysis"]["jpeg_analysis"]["status"], "completed")
            self.assertEqual(result["overall_assessment"]["label"], ASSESSMENT_INCOMPLETE)
            self.assertTrue((artifact_dir / "original_preview.png").is_file())
            self.assertTrue((artifact_dir / "ela_map.png").is_file())
            self.assertTrue((artifact_dir / "noise_map.png").is_file())

    def test_pipeline_rejects_corrupted_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = ModelRegistry(
                efficientnet_dir=Path(tmp) / "eff",
                manipulation_dir=Path(tmp) / "manip",
                unet_dir=Path(tmp) / "unet",
            )
            with self.assertRaises(FileValidationError):
                analyze_image_bytes(b"corrupted_bytes", filename="bad.jpg", registry=registry)

    def test_evidence_aggregation_preserves_sources_and_avoids_score_averaging(self) -> None:
        agg = aggregate_image_evidence(
            ai_detection={
                "status": "completed",
                "predicted_class": "ai_generated",
                "confidence": 0.88,
            },
            manipulation_detection={
                "status": "completed",
                "predicted_class": "authentic",
                "confidence": 0.91,
            },
            forensic_analysis={
                "ela": {"status": "completed", "indicator_level": "elevated", "regional_variance_ratio": 2.4},
                "noise_analysis": {"status": "completed", "indicator_level": "low", "regional_block_std": {"coefficient_of_variation": 0.2}},
                "jpeg_analysis": {"status": "completed", "indicator_level": "low", "blockiness_8x8_ratio": 1.05},
                "exif": {"status": "completed", "exif_present": False, "software_hints_detected": []},
            },
            unet_result={"unet_available": False},
        )
        self.assertEqual(agg["label"], ASSESSMENT_MULTIPLE)
        self.assertTrue(agg["suspicious_indicator_present"])
        sources = {f["source"] for f in agg["supporting_findings"]}
        self.assertIn("EfficientNet-B0", sources)
        self.assertIn("Image Manipulation Classifier", sources)
        self.assertIn("Error Level Analysis (ELA)", sources)

    def test_pipeline_full_end_to_end_with_loaded_keras_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eff_dir = base / "eff"
            manip_dir = base / "manip"
            unet_dir = base / "unet"
            eff_dir.mkdir()
            manip_dir.mkdir()
            unet_dir.mkdir()

            eff_model = build_efficientnet_b0_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            )
            eff_model.save(eff_dir / "efficientnet_ai_detector.keras")
            (eff_dir / "class_labels.json").write_text(
                json.dumps({"0": "real", "1": "ai_generated"}), encoding="utf-8"
            )

            manip_model = build_manipulation_classifier_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            )
            manip_model.save(manip_dir / "manipulation_classifier.keras")
            (manip_dir / "class_labels.json").write_text(
                json.dumps({"0": "authentic", "1": "manipulated"}), encoding="utf-8"
            )

            unet_model = build_unet_localization_model(
                input_shape=(128, 128, 3), base_filters=8
            )
            unet_model.save(unet_dir / "unet_localizer.keras")
            (unet_dir / "model_meta.json").write_text(
                json.dumps(
                    {
                        "input_size": [128, 128],
                        "color_mode": "RGB",
                        "normalization": "rescale_0_1",
                        "mask_threshold": 0.5,
                    }
                ),
                encoding="utf-8",
            )

            registry = ModelRegistry(
                efficientnet_dir=eff_dir,
                manipulation_dir=manip_dir,
                unet_dir=unet_dir,
            )
            loaded_map = registry.load_all()
            self.assertTrue(all(loaded_map.values()))

            artifact_dir = base / "artifacts"
            result = analyze_image_bytes(
                _make_jpeg_bytes(240, 240),
                filename="fixture_test.jpg",
                registry=registry,
                artifact_dir=artifact_dir,
                analysis_id="keras-e2e-001",
            )

            self.assertEqual(result["ai_detection"]["status"], "completed")
            self.assertEqual(result["manipulation_detection"]["status"], "completed")
            self.assertTrue(result["explainability"]["unet_available"])
            self.assertEqual(result["explainability"]["mask_path"], "unet_mask.png")
            self.assertTrue((artifact_dir / "unet_mask.png").is_file())
            self.assertGreaterEqual(result["processing_time_ms"], 0.0)

            # Also verify analyze_rgb_frame reuses the exact same Phase 5 pipeline
            frame_rgb = np.full((180, 240, 3), 120, dtype=np.uint8)
            frame_res = analyze_rgb_frame(
                frame_rgb, registry=registry, frame_id="frame-001"
            )
            self.assertEqual(frame_res["ai_detection"]["status"], "completed")
            self.assertEqual(frame_res["forensic_analysis"]["exif"]["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
