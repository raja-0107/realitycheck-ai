"""Phase 9 tests: ReportLab PDF report generation for image and video analyses."""

from __future__ import annotations

import io
import json
import subprocess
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
from app.reports.pdf_generator import PDFGenerationError, generate_investigation_pdf
from app.services.image_pipeline import analyze_image_bytes
from app.services.model_registry import ModelRegistry
from app.video_analysis.video_pipeline import analyze_video_file


def _make_jpeg_bytes() -> bytes:
    rng = np.random.default_rng(77)
    arr = rng.integers(30, 220, size=(180, 220, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_mp4(dest: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2.0:size=160x120:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        check=True,
    )


class TestPhase9PDFReports(unittest.TestCase):
    """Automated tests verifying Phase 9 PDF generation from real Phase 5 and Phase 6 outputs."""

    def test_generate_pdf_for_image_with_special_chars_and_evidence(self) -> None:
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

            artifact_dir = base / "artifacts"
            result = analyze_image_bytes(
                _make_jpeg_bytes(),
                filename="photo&<test>.jpg",
                registry=registry,
                artifact_dir=artifact_dir,
                analysis_id="pdf-img-001",
            )

            pdf_path = base / "reports" / "pdf-img-001.pdf"
            out = generate_investigation_pdf(
                analysis_result=result,
                output_pdf_path=pdf_path,
                artifact_dir=artifact_dir,
            )
            self.assertTrue(out.is_file())
            raw_pdf = out.read_bytes()
            self.assertTrue(raw_pdf.startswith(b"%PDF-"))
            self.assertGreater(len(raw_pdf), 5000)

    def test_generate_pdf_for_video_with_timeline_thumbnails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            registry = ModelRegistry(
                efficientnet_dir=base / "eff",
                manipulation_dir=base / "manip",
                unet_dir=base / "unet",
            )
            registry.load_all()

            vid_path = base / "clip.mp4"
            _make_mp4(vid_path)
            artifact_dir = base / "vid_artifacts"
            vid_result = analyze_video_file(
                video_path=vid_path,
                original_filename="clip.mp4",
                sample_interval_seconds=1.0,
                registry=registry,
                artifact_dir=artifact_dir,
                analysis_id="pdf-vid-001",
            )

            pdf_path = base / "reports" / "pdf-vid-001.pdf"
            out = generate_investigation_pdf(
                analysis_result=vid_result,
                output_pdf_path=pdf_path,
                artifact_dir=artifact_dir,
            )
            self.assertTrue(out.is_file())
            raw_pdf = out.read_bytes()
            self.assertTrue(raw_pdf.startswith(b"%PDF-"))
            self.assertGreater(len(raw_pdf), 3000)

    def test_generate_pdf_rejects_invalid_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PDFGenerationError):
                generate_investigation_pdf({}, Path(tmp) / "invalid.pdf")


if __name__ == "__main__":
    unittest.main()
