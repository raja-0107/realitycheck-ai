"""Phase 2 tests: Image Manipulation Classifier and optional U-Net localizer."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.image_analysis.manipulation_detector import (
    ImageManipulationDetector,
    build_manipulation_classifier_model,
)
from app.image_analysis.unet_localizer import (
    UNetRegionLocalizer,
    build_unet_localization_model,
)

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None


class TestPhase2MissingWeightsHonesty(unittest.TestCase):
    """Ensure Phase 2 detectors never invent predictions or fake masks when weights are absent."""

    def test_manipulation_detector_missing_weights(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            detector = ImageManipulationDetector(model_dir=Path(empty_dir))
            self.assertFalse(detector.load())
            self.assertFalse(detector.is_loaded)
            self.assertEqual(detector.status, "weights_missing")

            result = detector.predict(None)  # type: ignore[arg-type]
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["predicted_class"])
            self.assertIsNone(result["confidence"])
            self.assertIsNone(result["class_probabilities"])
            self.assertTrue(len(result["limitations"]) > 0)

    def test_unet_missing_weights_produces_no_fake_mask(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            localizer = UNetRegionLocalizer(model_dir=Path(empty_dir))
            self.assertFalse(localizer.load())
            self.assertFalse(localizer.is_loaded)
            self.assertEqual(localizer.status, "weights_missing")

            result = localizer.localize(None)  # type: ignore[arg-type]
            self.assertFalse(result["unet_available"])
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["mask_array"])
            self.assertIsNone(result["suspicious_area_ratio"])

    def test_metadata_loading_preserves_custom_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            (model_dir / "class_labels.json").write_text(
                json.dumps({"0": "clean", "1": "spliced", "2": "copy_move"}),
                encoding="utf-8",
            )
            (model_dir / "model_meta.json").write_text(
                json.dumps(
                    {
                        "input_size": [299, 299],
                        "color_mode": "RGB",
                        "normalization": "rescale_0_1",
                        "last_conv_layer_name": "block14_sepconv2_act",
                    }
                ),
                encoding="utf-8",
            )

            detector = ImageManipulationDetector(model_dir=model_dir)
            detector._load_metadata()
            self.assertEqual(detector.class_labels[2], "copy_move")
            self.assertEqual(detector.preprocessing_config.target_size, (299, 299))
            self.assertEqual(detector.preprocessing_config.normalization, "rescale_0_1")
            self.assertEqual(detector.last_conv_layer_name, "block14_sepconv2_act")


@unittest.skipUnless(HAS_TF and HAS_PIL and HAS_NUMPY, "TensorFlow 2.x, Pillow, NumPy required")
class TestPhase2KerasModels(unittest.TestCase):
    """Pipeline verification using un-pretrained Keras test fixtures."""

    def test_manipulation_classifier_save_load_predict(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            model = build_manipulation_classifier_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            )
            model.save(model_dir / "manipulation_classifier.keras")
            (model_dir / "class_labels.json").write_text(
                json.dumps({"0": "authentic", "1": "manipulated"}), encoding="utf-8"
            )
            (model_dir / "model_meta.json").write_text(
                json.dumps(
                    {
                        "input_size": [224, 224],
                        "color_mode": "RGB",
                        "normalization": "minus_1_to_1",
                        "positive_label_index": 1,
                    }
                ),
                encoding="utf-8",
            )

            detector = ImageManipulationDetector(model_dir=model_dir)
            self.assertTrue(detector.load())
            self.assertIsNotNone(detector.last_conv_layer_name)

            sample_rgb = np.full((300, 300, 3), 90, dtype=np.uint8)
            output = detector.predict(sample_rgb)
            self.assertEqual(output["status"], "completed")
            self.assertIn(output["predicted_class"], {"authentic", "manipulated"})
            self.assertAlmostEqual(sum(output["class_probabilities"].values()), 1.0, places=4)

    def test_unet_save_load_localize(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            model = build_unet_localization_model(input_shape=(128, 128, 3), base_filters=8)
            model.save(model_dir / "unet_localizer.keras")
            (model_dir / "model_meta.json").write_text(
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

            localizer = UNetRegionLocalizer(model_dir=model_dir)
            self.assertTrue(localizer.load())

            sample_rgb = np.full((200, 200, 3), 120, dtype=np.uint8)
            result = localizer.localize(sample_rgb)
            self.assertTrue(result["unet_available"])
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["mask_array"].shape, (128, 128))
            self.assertGreaterEqual(result["suspicious_area_ratio"], 0.0)
            self.assertLessEqual(result["suspicious_area_ratio"], 1.0)

    def test_colab_manipulation_detector_export_and_compatibility_check(self) -> None:
        import numpy as np
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            model = build_manipulation_classifier_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            )
            model.save(model_dir / "manipulation_detector.keras")
            (model_dir / "class_labels.json").write_text(
                json.dumps({"0": "authentic", "1": "manipulated"}), encoding="utf-8"
            )
            (model_dir / "preprocessing_config.json").write_text(
                json.dumps(
                    {
                        "input_size": [224, 224],
                        "color_mode": "RGB",
                        "normalization": "minus_1_to_1",
                        "positive_label_index": 1,
                    }
                ),
                encoding="utf-8",
            )

            detector = ImageManipulationDetector(model_dir=model_dir)
            self.assertTrue(detector.load())
            self.assertEqual(detector.model_path.name, "manipulation_detector.keras")
            out = detector.predict(np.zeros((256, 256, 3), dtype=np.uint8))
            self.assertEqual(out["status"], "completed")

            bad_dir = Path(tmp_dir) / "bad"
            bad_dir.mkdir()
            bad_model = tf.keras.Sequential([tf.keras.Input(shape=(16,)), tf.keras.layers.Dense(1)])
            bad_model.save(bad_dir / "manipulation_detector.keras")
            bad_det = ImageManipulationDetector(model_dir=bad_dir)
            self.assertFalse(bad_det.load())
            self.assertEqual(bad_det.status, "load_failed")

    def test_colab_unet_detector_export_and_compatibility_check(self) -> None:
        import numpy as np
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            model = build_unet_localization_model(input_shape=(256, 256, 3), base_filters=8)
            model.save(model_dir / "unet_detector.keras")
            (model_dir / "preprocessing_config.json").write_text(
                json.dumps(
                    {
                        "input_size": [256, 256],
                        "color_mode": "RGB",
                        "normalization": "rescale_0_1",
                        "mask_threshold": 0.5,
                    }
                ),
                encoding="utf-8",
            )

            localizer = UNetRegionLocalizer(model_dir=model_dir)
            self.assertTrue(localizer.load())
            self.assertEqual(localizer.model_path.name, "unet_detector.keras")
            out = localizer.localize(np.zeros((192, 192, 3), dtype=np.uint8))
            self.assertTrue(out["unet_available"])
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["mask_array"].shape, (256, 256))

            # Classifier output (2D) should fail U-Net 4D segmentation shape compatibility
            bad_dir = Path(tmp_dir) / "bad_unet"
            bad_dir.mkdir()
            bad_model = tf.keras.Sequential(
                [
                    tf.keras.Input(shape=(256, 256, 3)),
                    tf.keras.layers.GlobalAveragePooling2D(),
                    tf.keras.layers.Dense(1, activation="sigmoid"),
                ]
            )
            bad_model.save(bad_dir / "unet_detector.keras")
            bad_loc = UNetRegionLocalizer(model_dir=bad_dir)
            self.assertFalse(bad_loc.load())
            self.assertEqual(bad_loc.status, "load_failed")


if __name__ == "__main__":
    unittest.main()
