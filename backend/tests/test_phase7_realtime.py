"""Phase 7 tests: real-time frame sampling, downscaling, latency telemetry, and camera errors."""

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
from app.services.model_registry import ModelRegistry
from app.utils.file_validation import FileValidationError
from app.video_analysis.realtime_analyzer import (
    CameraUnavailableError,
    RealtimeAnalysisSession,
    RealtimeConfig,
    analyze_live_frame_bytes,
    capture_single_camera_frame,
    resize_frame_if_needed,
)


def _encode_jpeg_bytes(width: int = 800, height: int = 600) -> bytes:
    rng = np.random.default_rng(55)
    arr = rng.integers(20, 230, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class TestPhase7RealtimeAnalysis(unittest.TestCase):
    """Automated tests verifying Phase 7 sampling, resizing, and performance measurement."""

    def test_resize_frame_preserves_aspect_ratio(self) -> None:
        large = np.zeros((1080, 1920, 3), dtype=np.uint8)
        resized = resize_frame_if_needed(large, max_dimension=640)
        self.assertEqual(resized.shape, (360, 640, 3))

        small = np.zeros((240, 320, 3), dtype=np.uint8)
        untouched = resize_frame_if_needed(small, max_dimension=640)
        self.assertEqual(untouched.shape, (240, 320, 3))

    def test_realtime_session_sampling_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            registry = ModelRegistry(
                efficientnet_dir=base / "eff",
                manipulation_dir=base / "manip",
                unet_dir=base / "unet",
            )
            registry.load_all()

            session = RealtimeAnalysisSession(
                config=RealtimeConfig(sample_interval_ms=500, max_frame_dimension=320),
                registry=registry,
            )
            frame = np.full((480, 640, 3), 120, dtype=np.uint8)

            # Frame 1 at t=1.0s -> analyzed
            r1 = session.submit_rgb_frame(frame, now=1.00)
            self.assertEqual(r1["status"], "analyzed")

            # Frame 2 at t=1.1s (100ms later < 500ms) -> skipped
            r2 = session.submit_rgb_frame(frame, now=1.10)
            self.assertEqual(r2["status"], "skipped_sampling")

            # Frame 3 at t=1.6s (600ms later >= 500ms) -> analyzed
            r3 = session.submit_rgb_frame(frame, now=1.60)
            self.assertEqual(r3["status"], "analyzed")

            perf = session.performance_metrics(now=2.00)
            self.assertEqual(perf["frames_captured"], 3)
            self.assertEqual(perf["frames_analyzed"], 2)
            self.assertEqual(perf["frames_skipped"], 1)
            self.assertGreaterEqual(perf["last_processing_ms"], 0.0)
            self.assertGreaterEqual(perf["average_processing_ms"], 0.0)
            self.assertGreater(perf["analysis_frequency_hz"], 0.0)

    def test_analyze_live_frame_bytes_with_keras_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            eff_dir = base / "eff"
            manip_dir = base / "manip"
            eff_dir.mkdir()
            manip_dir.mkdir()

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

            registry = ModelRegistry(
                efficientnet_dir=eff_dir,
                manipulation_dir=manip_dir,
                unet_dir=base / "unet",
            )
            registry.load_all()

            live_bytes = _encode_jpeg_bytes(width=1280, height=720)
            res = analyze_live_frame_bytes(
                live_bytes,
                registry=registry,
                config=RealtimeConfig(max_frame_dimension=640),
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["original_resolution"], "1280x720")
            self.assertEqual(res["processed_resolution"], "640x360")
            self.assertEqual(res["ai_detection"]["status"], "completed")
            self.assertEqual(res["manipulation_detection"]["status"], "completed")
            self.assertGreaterEqual(res["processing_time_ms"], 0.0)

    def test_invalid_live_frame_and_unavailable_camera(self) -> None:
        with self.assertRaises(FileValidationError):
            analyze_live_frame_bytes(b"bad_frame_bytes", filename="bad.jpg")

        with self.assertRaises(CameraUnavailableError):
            capture_single_camera_frame(camera_index=99)


if __name__ == "__main__":
    unittest.main()
