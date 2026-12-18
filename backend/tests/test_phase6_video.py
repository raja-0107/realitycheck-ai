"""Phase 6 tests: video validation, metadata, frame sampling, fault tolerance, and assessment."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.image_analysis.efficientnet_detector import build_efficientnet_b0_model
from app.image_analysis.manipulation_detector import build_manipulation_classifier_model
from app.services.evidence_aggregator import (
    ASSESSMENT_AI_GENERATED,
    ASSESSMENT_INCONCLUSIVE,
)
from app.services.model_registry import ModelRegistry
from app.video_analysis import (
    VideoValidationError,
    aggregate_video_assessment,
    analyze_video_file,
    extract_sampled_frames,
    validate_video_file,
)


def _create_sample_video(dest: Path, fps: float = 10.0, num_frames: int = 30, size: tuple[int, int] = (160, 120)) -> None:
    """Create a real playable video file using OpenCV or FFmpeg for testing."""
    w, h = size
    ext = dest.suffix.lower()
    if ext == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(dest), fourcc, fps, (w, h))
        for i in range(num_frames):
            frame = np.full((h, w, 3), (i * 7) % 255, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return

    # Use ffmpeg for reliable mp4/mov encoding across headless environments
    duration = num_frames / fps
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size={w}x{h}:rate={fps}",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        check=True,
    )


class TestPhase6VideoAnalysis(unittest.TestCase):
    """Automated tests covering Phase 6 video decoding, sampling, and assessment."""

    def test_valid_mp4_avi_mov_metadata_and_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for idx, ext in enumerate([".mp4", ".avi", ".mov"]):
                vid_path = base / f"sample_{idx}{ext}"
                _create_sample_video(vid_path, fps=10.0, num_frames=30, size=(160, 120))
                meta = validate_video_file(vid_path, original_filename=vid_path.name)
                self.assertEqual(meta.width, 160)
                self.assertEqual(meta.height, 120)
                self.assertAlmostEqual(meta.fps, 10.0, delta=1.5)

                frames = extract_sampled_frames(
                    vid_path,
                    meta,
                    sample_interval_seconds=1.0,
                    output_dir=base / f"thumbs_{idx}",
                )
                # 30 frames at 10fps sampled every 1.0s => 3 frames (t=0, 1, 2)
                self.assertEqual(len(frames), 3)
                self.assertEqual(frames[0].timestamp_seconds, 0.0)
                self.assertAlmostEqual(frames[1].timestamp_seconds, 1.0, delta=0.2)
                self.assertTrue((base / f"thumbs_{idx}" / "frame_0001.jpg").is_file())

    def test_rejects_corrupted_empty_and_unsupported_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            empty_mp4 = base / "empty.mp4"
            empty_mp4.write_bytes(b"")
            with self.assertRaises(VideoValidationError):
                validate_video_file(empty_mp4)

            corrupt_mp4 = base / "corrupt.mp4"
            corrupt_mp4.write_bytes(b"not_a_real_video_stream_0000")
            with self.assertRaises(VideoValidationError):
                validate_video_file(corrupt_mp4)

            bad_ext = base / "clip.mkv"
            bad_ext.write_bytes(b"1234567890")
            with self.assertRaises(VideoValidationError):
                validate_video_file(bad_ext)

    def test_single_suspicious_frame_does_not_label_whole_video_fake(self) -> None:
        frame_results = [
            {
                "status": "completed",
                "suspicious_indicator": True,
                "overall_assessment": {"label": ASSESSMENT_AI_GENERATED},
                "forensic_findings": {},
            },
            *[
                {
                    "status": "completed",
                    "suspicious_indicator": False,
                    "overall_assessment": {"label": "No strong suspicious indicators detected"},
                    "forensic_findings": {},
                }
                for _ in range(4)
            ],
        ]
        summary = aggregate_video_assessment(
            frame_results=frame_results,
            sample_interval_seconds=1.0,
            total_video_frames=150,
            ai_model_loaded=True,
            manipulation_model_loaded=True,
        )
        self.assertEqual(summary["suspicious_frames"], 1)
        self.assertEqual(summary["overall_assessment"]["label"], ASSESSMENT_INCONCLUSIVE)

    def test_video_pipeline_reuses_phase5_and_handles_frame_failure(self) -> None:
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

            vid_path = base / "test.mp4"
            _create_sample_video(vid_path, fps=10.0, num_frames=30)

            from app.video_analysis import video_pipeline as vp

            real_fn = vp.analyze_rgb_frame
            call_count = {"n": 0}

            def flaky_frame_runner(*args, **kwargs):
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise RuntimeError("Simulated single frame failure")
                return real_fn(*args, **kwargs)

            progress_updates = []
            with mock.patch.object(vp, "analyze_rgb_frame", side_effect=flaky_frame_runner):
                result = analyze_video_file(
                    video_path=vid_path,
                    original_filename="test.mp4",
                    sample_interval_seconds=1.0,
                    registry=registry,
                    artifact_dir=base / "artifacts",
                    analysis_id="vid-e2e-001",
                    progress_callback=lambda cur, tot: progress_updates.append((cur, tot)),
                )

            self.assertEqual(result["media_type"], "video")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["analysis_summary"]["frames_extracted"], 3)
            self.assertEqual(result["analysis_summary"]["frames_analyzed"], 2)
            self.assertEqual(result["analysis_summary"]["failed_frames"], 1)
            self.assertEqual(len(result["video_timeline"]), 3)
            self.assertEqual(result["frame_results"][1]["status"], "failed")
            self.assertEqual(progress_updates, [(1, 3), (2, 3), (3, 3)])


if __name__ == "__main__":
    unittest.main()
