"""Phase 8 tests: Grad-CAM on EfficientNet-B0, Manipulation Classifier, nested models, and pipelines."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.explainability.gradcam import compute_gradcam_heatmap
from app.explainability.visualizations import generate_gradcam_for_registry
from app.image_analysis.efficientnet_detector import build_efficientnet_b0_model
from app.image_analysis.manipulation_detector import build_manipulation_classifier_model
from app.image_analysis.preprocessing import PreprocessingConfig
from app.image_analysis.unet_localizer import build_unet_localization_model
from app.services.image_pipeline import analyze_image_bytes
from app.services.model_registry import ModelRegistry


def _make_sample_jpeg(width: int = 240, height: int = 180) -> bytes:
    rng = np.random.default_rng(88)
    arr = rng.integers(25, 230, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestPhase8Explainability(unittest.TestCase):
    """Automated tests verifying TensorFlow GradientTape Grad-CAM and Phase 5/8 integration."""

    def test_gradcam_unavailable_without_loaded_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            registry = ModelRegistry(
                efficientnet_dir=base / "eff",
                manipulation_dir=base / "manip",
                unet_dir=base / "unet",
            )
            registry.load_all()
            rgb = np.full((128, 128, 3), 120, dtype=np.uint8)
            res = generate_gradcam_for_registry(registry, rgb, artifact_dir=base / "out")
            self.assertFalse(res["gradcam_available"])
            self.assertIsNone(res["heatmap_path"])
            self.assertTrue(len(res["limitations"]) > 0)

    def test_gradcam_unavailable_on_non_conv_mlp_model(self) -> None:
        inp = tf.keras.Input(shape=(32, 32, 3))
        x = tf.keras.layers.Flatten()(inp)
        out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        mlp = tf.keras.Model(inp, out)

        rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
        cam = compute_gradcam_heatmap(
            model=mlp,
            model_name="NonConvMLP",
            rgb_image=rgb,
            preprocessing_config=PreprocessingConfig(target_size=(32, 32)),
        )
        self.assertFalse(cam.available)
        self.assertIsNone(cam.target_layer)

    def test_gradcam_works_on_nested_submodel_architecture(self) -> None:
        backbone_in = tf.keras.Input(shape=(64, 64, 3))
        b = tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu", name="inner_conv")(backbone_in)
        backbone = tf.keras.Model(backbone_in, b, name="nested_backbone")

        outer_in = tf.keras.Input(shape=(64, 64, 3))
        x = backbone(outer_in)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        outer_out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
        nested_model = tf.keras.Model(outer_in, outer_out)

        rgb = np.random.default_rng(5).integers(0, 255, size=(90, 120, 3), dtype=np.uint8)
        cam = compute_gradcam_heatmap(
            model=nested_model,
            model_name="NestedModel",
            rgb_image=rgb,
            preprocessing_config=PreprocessingConfig(target_size=(64, 64), normalization="rescale_0_1"),
        )
        self.assertTrue(cam.available)
        self.assertEqual(cam.target_layer, "nested_backbone/inner_conv")
        self.assertEqual(cam.heatmap_rgb.shape, (90, 120, 3))
        self.assertEqual(cam.overlay_rgb.shape, (90, 120, 3))

    def test_phase5_pipeline_produces_gradcam_and_unet_overlays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eff_dir = base / "eff"
            manip_dir = base / "manip"
            unet_dir = base / "unet"
            eff_dir.mkdir()
            manip_dir.mkdir()
            unet_dir.mkdir()

            build_efficientnet_b0_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            ).save(eff_dir / "efficientnet_ai_detector.keras")
            (eff_dir / "class_labels.json").write_text(
                json.dumps({"0": "real", "1": "ai_generated"}), encoding="utf-8"
            )

            build_manipulation_classifier_model(
                num_classes=2, input_shape=(224, 224, 3), weights=None
            ).save(manip_dir / "manipulation_classifier.keras")
            (manip_dir / "class_labels.json").write_text(
                json.dumps({"0": "authentic", "1": "manipulated"}), encoding="utf-8"
            )

            build_unet_localization_model(
                input_shape=(128, 128, 3), base_filters=8
            ).save(unet_dir / "unet_localizer.keras")
            (unet_dir / "model_meta.json").write_text(
                json.dumps(
                    {
                        "input_size": [128, 128],
                        "color_mode": "RGB",
                        "normalization": "rescale_0_1",
                    }
                ),
                encoding="utf-8",
            )

            registry = ModelRegistry(
                efficientnet_dir=eff_dir,
                manipulation_dir=manip_dir,
                unet_dir=unet_dir,
            )
            registry.load_all()

            artifact_dir = base / "artifacts"
            result = analyze_image_bytes(
                _make_sample_jpeg(240, 180),
                filename="xai_test.jpg",
                registry=registry,
                artifact_dir=artifact_dir,
                analysis_id="xai-e2e-001",
            )

            xai = result["explainability"]
            self.assertTrue(xai["gradcam_available"])
            self.assertEqual(xai["target_model"], "EfficientNet-B0")
            self.assertIsNotNone(xai["target_layer"])
            self.assertEqual(xai["heatmap_path"], "gradcam_heatmap.png")
            self.assertEqual(xai["overlay_path"], "gradcam_overlay.png")
            self.assertEqual(xai["manipulation_heatmap_path"], "manipulation_gradcam_heatmap.png")
            self.assertEqual(xai["unet_overlay_path"], "unet_overlay.png")
            self.assertTrue((artifact_dir / "gradcam_heatmap.png").is_file())
            self.assertTrue((artifact_dir / "gradcam_overlay.png").is_file())
            self.assertTrue((artifact_dir / "manipulation_gradcam_heatmap.png").is_file())
            self.assertTrue((artifact_dir / "unet_overlay.png").is_file())


if __name__ == "__main__":
    unittest.main()
