"""Phase 3 tests: model verification, environment inspection, and evaluation metrics."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.image_analysis.efficientnet_detector import (
    EfficientNetAIDetector,
    build_efficientnet_b0_model,
)
from app.image_analysis.manipulation_detector import ImageManipulationDetector
from app.image_analysis.model_verification import (
    compute_classification_metrics,
    inspect_runtime_environment,
    verify_all_models,
    verify_model_contract,
)
from app.image_analysis.unet_localizer import UNetRegionLocalizer

HAS_TF = importlib.util.find_spec("tensorflow") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None


class TestPhase3VerificationAndMetrics(unittest.TestCase):
    """Pure-Python tests verifying Phase 3 metrics and honest contract reporting."""

    def test_compute_classification_metrics_exact(self) -> None:
        y_true = ["real", "real", "ai_generated", "ai_generated", "ai_generated"]
        y_pred = ["real", "ai_generated", "ai_generated", "ai_generated", "real"]
        metrics = compute_classification_metrics(
            y_true, y_pred, labels=["real", "ai_generated"]
        )
        self.assertEqual(metrics["total_samples"], 5)
        self.assertAlmostEqual(metrics["accuracy"], 0.6, places=4)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 2]])
        self.assertAlmostEqual(metrics["per_class"]["real"]["precision"], 0.5, places=4)
        self.assertAlmostEqual(
            metrics["per_class"]["ai_generated"]["recall"], 2 / 3, places=4
        )

    def test_compute_classification_metrics_rejects_empty_or_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            compute_classification_metrics([], [])
        with self.assertRaises(ValueError):
            compute_classification_metrics(["real"], ["real", "real"])

    def test_environment_inspection_records_actual_python_version(self) -> None:
        env = inspect_runtime_environment()
        self.assertIn("python_version", env)
        self.assertIn("tensorflow", env["dependencies"])
        self.assertIsInstance(env["dependencies"]["tensorflow"]["installed"], bool)

    def test_verify_all_models_reports_unloaded_without_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            report = verify_all_models(
                efficientnet=EfficientNetAIDetector(model_dir=base / "eff"),
                manipulation=ImageManipulationDetector(model_dir=base / "manip"),
                unet=UNetRegionLocalizer(model_dir=base / "unet"),
                sample_rgb=None,
            )
            for key in ("efficientnet", "manipulation_classifier", "unet"):
                entry = report["models"][key]
                self.assertFalse(entry["contract_verified"])
                self.assertEqual(
                    entry["inference_smoke_test"]["status"], "skipped_model_not_loaded"
                )


@unittest.skipUnless(HAS_TF and HAS_NUMPY and HAS_PIL, "TensorFlow 2.x, NumPy, Pillow required")
class TestPhase3TensorFlowContractSmoke(unittest.TestCase):
    """Verify loaded Keras model contract and measured latency on a temporary fixture."""

    def test_verify_model_contract_with_loaded_fixture(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            model = build_efficientnet_b0_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            )
            model.save(model_dir / "efficientnet_ai_detector.keras")

            detector = EfficientNetAIDetector(model_dir=model_dir)
            self.assertTrue(detector.load())

            sample = np.full((224, 224, 3), 110, dtype=np.uint8)
            verification = verify_model_contract(detector, sample_rgb=sample)
            self.assertTrue(verification["contract_verified"])
            self.assertEqual(verification["inference_smoke_test"]["status"], "passed")
            self.assertGreaterEqual(verification["inference_smoke_test"]["inference_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
