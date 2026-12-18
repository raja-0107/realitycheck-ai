"""Phase 4 tests: ELA, EXIF metadata, Noise analysis, JPEG compression, and runner."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.forensic import (
    analyze_exif_metadata,
    analyze_jpeg_compression,
    run_all_forensics,
    run_error_level_analysis,
    run_noise_analysis,
)


def _encode_image(arr: np.ndarray, fmt: str = "JPEG", quality: int = 92, exif: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    save_kwargs = {"format": fmt}
    if fmt == "JPEG":
        save_kwargs["quality"] = quality
    if exif is not None:
        save_kwargs["exif"] = exif
    img.save(buf, **save_kwargs)
    return buf.getvalue()


class TestPhase4Forensics(unittest.TestCase):
    """Automated tests verifying all four Phase 4 digital forensic techniques."""

    def test_ela_jpeg_and_png_caveat(self) -> None:
        rng = np.random.default_rng(42)
        arr = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)

        jpeg_bytes = _encode_image(arr, fmt="JPEG", quality=85)
        summary_jpg, ela_map_jpg = run_error_level_analysis(jpeg_bytes, quality=90)
        self.assertEqual(summary_jpg["status"], "completed")
        self.assertEqual(summary_jpg["source_format"], "JPEG")
        self.assertEqual(ela_map_jpg.shape, (128, 128, 3))
        self.assertEqual(ela_map_jpg.dtype, np.uint8)
        self.assertGreaterEqual(summary_jpg["mean_error"], 0.0)

        png_bytes = _encode_image(arr, fmt="PNG")
        summary_png, _ = run_error_level_analysis(png_bytes, quality=90)
        self.assertEqual(summary_png["source_format"], "PNG")
        self.assertTrue(any("non-JPEG" in c for c in summary_png["caveats"]))

    def test_exif_handles_missing_and_present_metadata(self) -> None:
        arr = np.full((64, 64, 3), 140, dtype=np.uint8)

        no_exif_bytes = _encode_image(arr, fmt="PNG")
        no_exif_res = analyze_exif_metadata(no_exif_bytes)
        self.assertEqual(no_exif_res["status"], "completed")
        self.assertFalse(no_exif_res["exif_present"])
        self.assertTrue(
            any("NOT proof of manipulation" in c for c in no_exif_res["caveats"])
        )

        exif = Image.Exif()
        exif[0x010F] = "TestCam"
        exif[0x0110] = "ModelX"
        exif[0x0131] = "Adobe Photoshop 2026"
        with_exif_bytes = _encode_image(arr, fmt="JPEG", exif=exif.tobytes())
        exif_res = analyze_exif_metadata(with_exif_bytes)
        self.assertTrue(exif_res["exif_present"])
        self.assertEqual(exif_res["camera_make"], "TestCam")
        self.assertEqual(exif_res["camera_model"], "ModelX")
        self.assertIn("photoshop", exif_res["software_hints_detected"])

    def test_noise_analysis_detects_mixed_region_variance(self) -> None:
        rng = np.random.default_rng(7)
        smooth_with_noisy_patch = np.full((128, 128, 3), 120, dtype=np.uint8)
        smooth_with_noisy_patch[16:64, 16:64] = rng.integers(
            60, 190, size=(48, 48, 3), dtype=np.uint8
        )

        summary, noise_map = run_noise_analysis(smooth_with_noisy_patch)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(noise_map.shape, (128, 128, 3))
        self.assertGreater(
            summary["regional_block_std"]["coefficient_of_variation"], 0.5
        )

    def test_jpeg_compression_analysis_on_jpeg_and_png(self) -> None:
        rng = np.random.default_rng(99)
        arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)

        jpg_bytes = _encode_image(arr, fmt="JPEG", quality=75)
        jpg_res = analyze_jpeg_compression(jpg_bytes)
        self.assertEqual(jpg_res["status"], "completed")
        self.assertTrue(jpg_res["native_jpeg_tables_present"])
        self.assertGreaterEqual(jpg_res["quantization_table_count"], 1)
        self.assertEqual(len(jpg_res["recompression_curve"]), 7)

        png_bytes = _encode_image(arr, fmt="PNG")
        png_res = analyze_jpeg_compression(png_bytes)
        self.assertFalse(png_res["native_jpeg_tables_present"])
        self.assertEqual(png_res["quantization_table_count"], 0)

    def test_run_all_forensics_saves_maps(self) -> None:
        rng = np.random.default_rng(123)
        arr = rng.integers(20, 230, size=(96, 96, 3), dtype=np.uint8)
        jpg_bytes = _encode_image(arr, fmt="JPEG", quality=88)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            result = run_all_forensics(jpg_bytes, output_dir=out_dir)
            self.assertEqual(result["forensic_analysis"]["ela"]["status"], "completed")
            self.assertEqual(result["forensic_analysis"]["exif"]["status"], "completed")
            self.assertEqual(
                result["forensic_analysis"]["noise_analysis"]["status"], "completed"
            )
            self.assertEqual(
                result["forensic_analysis"]["jpeg_analysis"]["status"], "completed"
            )
            self.assertTrue((out_dir / "ela_map.png").is_file())
            self.assertTrue((out_dir / "noise_map.png").is_file())


if __name__ == "__main__":
    unittest.main()
