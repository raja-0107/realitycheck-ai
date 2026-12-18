"""Phase 1 tests: config, file validation, preprocessing, and EfficientNet-B0 detector."""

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

from app.core.config import settings
from app.image_analysis.efficientnet_detector import (
    EfficientNetAIDetector,
    build_efficientnet_b0_model,
)
from app.image_analysis.preprocessing import PreprocessingConfig, preprocess_image_array
from app.utils.file_validation import (
    FileValidationError,
    detect_image_magic_format,
    sanitize_filename,
    validate_image_bytes,
    validate_safe_subpath,
)

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None


class TestPhase1CoreAndSecurity(unittest.TestCase):
    """Pure-Python tests that verify Phase 1 security, config, and honest fallbacks."""

    def test_settings_paths_and_limits(self) -> None:
        self.assertEqual(settings.project_name, "REALITYCHECK AI")
        self.assertIn(".jpg", settings.allowed_image_extensions)
        self.assertIn(".webp", settings.allowed_image_extensions)
        self.assertGreater(settings.max_image_size_bytes, 0)

    def test_sanitize_filename_strips_traversal(self) -> None:
        cleaned = sanitize_filename("../../etc/passwd?bad.jpg")
        self.assertNotIn("..", cleaned)
        self.assertNotIn("/", cleaned)

    def test_validate_safe_subpath_blocks_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inside = base / "report.pdf"
            self.assertEqual(validate_safe_subpath(base, inside), inside.resolve())
            with self.assertRaises(FileValidationError):
                validate_safe_subpath(base, base.parent / "outside.pdf")

    def test_magic_bytes_detection(self) -> None:
        self.assertEqual(detect_image_magic_format(b"\xff\xd8\xff\xe0" + b"0" * 16), "JPEG")
        self.assertEqual(
            detect_image_magic_format(b"\x89PNG\r\n\x1a\n" + b"0" * 16), "PNG"
        )
        self.assertEqual(
            detect_image_magic_format(b"RIFF\x00\x00\x00\x00WEBP" + b"0" * 8), "WEBP"
        )
        self.assertIsNone(detect_image_magic_format(b"NOT_AN_IMAGE_1234"))

    def test_missing_weights_returns_honest_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            detector = EfficientNetAIDetector(model_dir=Path(empty_dir))
            loaded = detector.load()
            self.assertFalse(loaded)
            self.assertFalse(detector.is_loaded)
            self.assertEqual(detector.status, "weights_missing")

            result = detector.predict(None)  # type: ignore[arg-type]
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["predicted_class"])
            self.assertIsNone(result["confidence"])
            self.assertIsNone(result["class_probabilities"])
            self.assertTrue(len(result["limitations"]) > 0)


@unittest.skipUnless(HAS_PIL and HAS_NUMPY, "Pillow and NumPy required for decode/preprocess tests")
class TestPhase1ImageValidationAndPreprocessing(unittest.TestCase):
    """Tests requiring Pillow and NumPy."""

    def _make_image_bytes(self, fmt: str = "JPEG", size: tuple[int, int] = (64, 64)) -> bytes:
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", size, color=(120, 45, 200)).save(buf, format=fmt)
        return buf.getvalue()

    def test_valid_formats_pass_decode_validation(self) -> None:
        for ext, fmt in [(".jpg", "JPEG"), (".png", "PNG"), (".webp", "WEBP")]:
            raw = self._make_image_bytes(fmt=fmt)
            info = validate_image_bytes(raw, f"sample{ext}")
            self.assertEqual(info.image_format, fmt)
            self.assertEqual(info.width, 64)
            self.assertEqual(info.height, 64)

    def test_corrupted_and_spoofed_files_rejected(self) -> None:
        with self.assertRaises(FileValidationError):
            validate_image_bytes(b"", "empty.jpg")
        with self.assertRaises(FileValidationError):
            validate_image_bytes(b"\xff\xd8\xff\xe0corrupted", "broken.jpg")
        png_bytes = self._make_image_bytes(fmt="PNG")
        with self.assertRaises(FileValidationError):
            validate_image_bytes(png_bytes, "fake.txt")

    def test_too_small_image_rejected(self) -> None:
        tiny = self._make_image_bytes(fmt="PNG", size=(8, 8))
        with self.assertRaises(FileValidationError):
            validate_image_bytes(tiny, "tiny.png")

    def test_preprocessing_output_shape_and_dtype(self) -> None:
        import numpy as np

        img = np.zeros((100, 120, 3), dtype=np.uint8)
        tensor = preprocess_image_array(
            img,
            PreprocessingConfig(
                target_size=(224, 224),
                color_mode="RGB",
                normalization="efficientnet_built_in",
            ),
        )
        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertEqual(tensor.dtype, np.float32)


@unittest.skipUnless(HAS_TF and HAS_PIL and HAS_NUMPY, "TensorFlow 2.x required for model graph tests")
class TestPhase1EfficientNetKerasPipeline(unittest.TestCase):
    """Pipeline verification using an un-pretrained Keras EfficientNet-B0 test fixture."""

    def test_build_save_load_and_predict_contract(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            model = build_efficientnet_b0_model(
                num_classes=2,
                input_shape=(224, 224, 3),
                weights=None,
            )
            model.save(model_dir / "efficientnet_ai_detector.keras")
            (model_dir / "class_labels.json").write_text(
                json.dumps({"0": "real", "1": "ai_generated"}), encoding="utf-8"
            )
            (model_dir / "model_meta.json").write_text(
                json.dumps(
                    {
                        "input_size": [224, 224],
                        "color_mode": "RGB",
                        "normalization": "efficientnet_built_in",
                        "positive_label_index": 1,
                    }
                ),
                encoding="utf-8",
            )

            detector = EfficientNetAIDetector(model_dir=model_dir)
            self.assertTrue(detector.load())
            self.assertTrue(detector.is_loaded)
            self.assertIsNotNone(detector.last_conv_layer_name)

            sample_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
            output = detector.predict(sample_rgb)
            self.assertEqual(output["status"], "completed")
            self.assertIn(output["predicted_class"], {"real", "ai_generated"})
            self.assertIsInstance(output["confidence"], float)
            self.assertAlmostEqual(sum(output["class_probabilities"].values()), 1.0, places=4)

    def test_colab_image_detector_export_and_compatibility_check(self) -> None:
        import numpy as np
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = Path(tmp_dir)
            model = build_efficientnet_b0_model(
                num_classes=2,
                input_shape=(224, 224, 3),
                weights=None,
            )
            model.save(model_dir / "image_detector.keras")
            (model_dir / "class_labels.json").write_text(
                json.dumps({"0": "real", "1": "ai_generated"}), encoding="utf-8"
            )
            (model_dir / "preprocessing_config.json").write_text(
                json.dumps(
                    {
                        "input_size": [224, 224],
                        "color_mode": "RGB",
                        "normalization": "efficientnet_built_in",
                        "positive_label_index": 1,
                    }
                ),
                encoding="utf-8",
            )

            detector = EfficientNetAIDetector(model_dir=model_dir)
            self.assertTrue(detector.load())
            self.assertEqual(detector.model_path.name, "image_detector.keras")
            out = detector.predict(np.zeros((180, 180, 3), dtype=np.uint8))
            self.assertEqual(out["status"], "completed")

            # Incompatible 2D non-image model should fail compatibility validation cleanly
            bad_dir = Path(tmp_dir) / "bad"
            bad_dir.mkdir()
            bad_model = tf.keras.Sequential([tf.keras.Input(shape=(16,)), tf.keras.layers.Dense(1)])
            bad_model.save(bad_dir / "image_detector.keras")
            bad_det = EfficientNetAIDetector(model_dir=bad_dir)
            self.assertFalse(bad_det.load())
            self.assertEqual(bad_det.status, "load_failed")


if __name__ == "__main__":
    unittest.main()
