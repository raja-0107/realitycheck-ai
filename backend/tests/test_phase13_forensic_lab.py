"""Phase 13 tests for Media Diff Lab, Advanced Forensics, and Unified Origin Attribution."""

from __future__ import annotations

import ast
import importlib.util
import io
import struct
import sys
import unittest
import zlib
from pathlib import Path
from typing import Dict, Tuple

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.attribution.c2pa_verifier import verify_c2pa_credentials
from app.attribution.metadata_extractor import extract_image_metadata
from app.attribution.origin_predictor import build_origin_attribution_summary
from app.attribution.tool_database import AI_GENERATION_TOOLS, match_tool_signatures
from app.lab.media_diff import compare_media_files

_EA_SPEC = importlib.util.spec_from_file_location(
    "evidence_aggregator_standalone",
    BACKEND_ROOT / "app" / "services" / "evidence_aggregator.py",
)
assert _EA_SPEC and _EA_SPEC.loader
_EA_MOD = importlib.util.module_from_spec(_EA_SPEC)
_EA_SPEC.loader.exec_module(_EA_MOD)
aggregate_image_evidence = _EA_MOD.aggregate_image_evidence


def _has_cv_stack() -> bool:
    return (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("cv2") is not None
        and importlib.util.find_spec("PIL") is not None
    )


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + ctype
        + payload
        + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
    )


def _build_minimal_png(
    text_chunks: Dict[str, str] | None = None,
    raw_chunks: Tuple[Tuple[bytes, bytes], ...] = (),
) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + (b"\x40\x80\xc0" * 16) for _ in range(16))
    idat = zlib.compress(raw_scanlines)
    parts = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    for k, v in (text_chunks or {}).items():
        parts.append(_png_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("latin-1")))
    for ctype, payload in raw_chunks:
        parts.append(_png_chunk(ctype, payload))
    parts.append(_png_chunk(b"IDAT", idat))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)


def _build_minimal_webp_with_c2pa(c2pa_payload: bytes) -> bytes:
    vp8x_payload = b"\x08\x00\x00\x00" + (1023).to_bytes(3, "little") + (1535).to_bytes(3, "little")
    vp8_payload = b"\x00\x00\x00\x9d\x01\x2a\x00\x04\x00\x06" + b"\x00" * 16
    chunks = [
        b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload,
        b"VP8 " + struct.pack("<I", len(vp8_payload)) + vp8_payload,
        b"C2PA" + struct.pack("<I", len(c2pa_payload)) + c2pa_payload + (b"\x00" if len(c2pa_payload) % 2 else b""),
    ]
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


class MediaDiffLabTests(unittest.TestCase):
    def test_identical_pngs_report_bit_identical(self) -> None:
        png = _build_minimal_png({"Software": "Canon DPP"})
        diff = compare_media_files(png, "orig.png", png, "copy.png", include_visual_diff=False)
        self.assertTrue(diff["identical_bytes"])
        self.assertEqual(diff["file_size_delta_bytes"], 0)
        self.assertEqual(diff["metadata_diff"]["added"], [])
        self.assertEqual(diff["metadata_diff"]["removed"], [])
        self.assertEqual(diff["metadata_diff"]["modified"], [])

    def test_diff_detects_stripped_modified_and_added_tags_and_c2pa_loss(self) -> None:
        left = _build_minimal_png(
            text_chunks={
                "Software": "Adobe Photoshop",
                "parameters": "Steps: 20, CFG scale: 7",
                "Artist": "Studio A",
            },
            raw_chunks=((b"caBX", b"c2pa.claimgenerator=Firefly"),),
        )
        right = _build_minimal_png(
            text_chunks={
                "Software": "Instagram Re-encoder",
                "Comment": "re-uploaded",
            }
        )
        diff = compare_media_files(left, "original.png", right, "reupload.png", include_visual_diff=False)
        self.assertFalse(diff["identical_bytes"])
        removed_keys = {item["key"] for item in diff["metadata_diff"]["removed"]}
        added_keys = {item["key"] for item in diff["metadata_diff"]["added"]}
        modified_keys = {item["key"] for item in diff["metadata_diff"]["modified"]}
        self.assertIn("PNG.Artist", removed_keys)
        self.assertIn("PNG.parameters", removed_keys)
        self.assertIn("PNG.Comment", added_keys)
        self.assertIn("PNG.Software", modified_keys)
        self.assertTrue(diff["provenance_diff"]["c2pa_stripped"])


class UnifiedOriginPredictorTests(unittest.TestCase):
    def test_webp_c2pa_cbor_openai_glued_tokens_detected(self) -> None:
        cbor_blob = (
            b"jumb\x00\x00\x00\x20c2pa.claim"
            b"\x6dsoftwareAgent\x64name\x66OpenAI"
            b"\x6dc2pa.actions\x6eChatGPT Image"
            b"\x78\x41http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
        )
        webp = _build_minimal_webp_with_c2pa(cbor_blob)
        meta = extract_image_metadata(webp, filename="file-7xk92.webp")
        matches = match_tool_signatures("image", meta["searchable_fields"], AI_GENERATION_TOOLS)
        self.assertTrue(matches, f"Expected OpenAI/ChatGPT match in {meta['searchable_fields']}")
        self.assertIn("ChatGPT", matches[0].tool_name)

        c2pa_res = verify_c2pa_credentials(raw_bytes=webp, filename="file-7xk92.webp", media_type="image")
        self.assertEqual(c2pa_res["status"], "UNVERIFIED_MANIFEST")
        self.assertIn("ChatGPT", str(c2pa_res.get("unverified_ai_generator_claim") or ""))

    def test_origin_predictor_never_returns_unknown_across_all_modalities(self) -> None:
        scenarios = [
            (
                "image",
                {"is_ai_generated": True, "is_manipulated": False, "classification": "AI-generated"},
                {"container_format": "WEBP", "dimensions": {"width": 1024, "height": 1536}, "exif_present": False},
                {"fft_analysis": {"indicator_level": "elevated"}},
                "stripped_image.webp",
            ),
            (
                "image",
                {"is_ai_generated": True, "is_manipulated": False, "classification": "AI-generated"},
                {"container_format": "JPEG", "dimensions": {"width": 1408, "height": 768}, "exif_present": False},
                {},
                "Gemini_Generated_Image_abc123.jpg",
            ),
            (
                "image",
                {"is_ai_generated": False, "is_manipulated": True, "classification": "Manipulated"},
                {"container_format": "JPEG", "dimensions": {"width": 1200, "height": 900}, "exif_present": False},
                {"copy_move": {"indicator_level": "elevated", "cluster_count": 2}},
                "edited_photo.jpg",
            ),
            (
                "image",
                {"is_ai_generated": False, "is_manipulated": False, "classification": "Real / Human-created"},
                {"container_format": "JPEG", "dimensions": {"width": 4000, "height": 3000}, "exif_present": False},
                {},
                "camera_photo.jpg",
            ),
            (
                "video",
                {"is_ai_generated": True, "is_manipulated": False, "classification": "AI-generated"},
                {"container_format": "MP4", "video_stream": {"width": 1280, "height": 720, "codec": "h264"}, "audio_stream": {"present": False}, "duration_seconds": 5.0},
                {},
                "clip.mp4",
            ),
            (
                "audio",
                {"is_ai_generated": True, "is_manipulated": False, "classification": "AI-generated"},
                {"container_format": "MP3", "audio_stream": {"sample_rate": 24000, "channels": 1}},
                {},
                "voice_clip.mp3",
            ),
        ]

        for media_type, cls_info, meta, forensics, fname in scenarios:
            summary = build_origin_attribution_summary(
                media_type=media_type,
                classification_info=cls_info,
                ai_tool_attribution={"tool": "Unknown", "status": "UNKNOWN"},
                editing_app_attribution={"application": "Unknown", "status": "UNKNOWN"},
                metadata=meta,
                c2pa_verification={"status": "NOT_FOUND", "verified": False, "c2pa_present": False},
                provenance_analysis={"provenance_status": "NONE"},
                forensic_analysis=forensics,
                filename=fname,
            )
            self.assertNotEqual(summary["primary_application"].strip().lower(), "unknown")
            self.assertNotEqual(summary["ai_generation_attribution"]["tool"].strip().lower(), "unknown")
            self.assertNotEqual(summary["editing_application_attribution"]["application"].strip().lower(), "unknown")


class AdvancedForensicsAndWiringTests(unittest.TestCase):
    def test_evidence_aggregator_includes_fft_double_compression_copy_move_without_altering_ml(self) -> None:
        ai_det = {"status": "completed", "predicted_class": "Real", "confidence": 0.91}
        manip_det = {"status": "completed", "predicted_class": "Unmanipulated", "confidence": 0.88}
        forensic = {
            "ela": {"status": "completed", "indicator_level": "low"},
            "noise_analysis": {"status": "completed", "indicator_level": "low"},
            "jpeg_analysis": {"status": "completed", "indicator_level": "low"},
            "fft_analysis": {
                "status": "completed",
                "indicator_level": "elevated",
                "spectral_spike_ratio": 2.45,
                "periodic_peak_ratio": 0.015,
            },
            "double_compression": {
                "status": "completed",
                "indicator_level": "elevated",
                "peak_ghost_quality": 70,
                "ghost_contrast_ratio": 2.85,
                "double_compression_suspected": True,
            },
            "copy_move": {
                "status": "completed",
                "indicator_level": "elevated",
                "coherent_cluster_count": 2,
                "clustered_match_pairs": 26,
            },
        }
        overall = aggregate_image_evidence(
            ai_det,
            manip_det,
            forensic,
            {"status": "unavailable"},
        )
        sources = {f["source"] for f in overall["supporting_findings"]}
        self.assertIn("2D FFT Spectrum Analysis", sources)
        self.assertIn("JPEG Ghost & Double-Compression Scan", sources)
        self.assertIn("Copy-Move Clone Detector", sources)
        self.assertTrue(overall["suspicious_indicator_present"])
        self.assertEqual(ai_det["confidence"], 0.91)
        self.assertEqual(manip_det["confidence"], 0.88)

    def test_lab_router_compare_endpoint_only_and_auth_protected(self) -> None:
        router_src = (BACKEND_ROOT / "app" / "api" / "lab_router.py").read_text(encoding="utf-8")
        tree = ast.parse(router_src)
        routes = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                        if dec.func.attr in {"get", "post"} and dec.args:
                            routes.append(ast.literal_eval(dec.args[0]))
        self.assertEqual(routes, ["/compare"])
        self.assertEqual(router_src.count("Depends(get_current_user)"), 1)

        main_src = (BACKEND_ROOT / "app" / "main.py").read_text(encoding="utf-8")
        self.assertIn("lab_router", main_src)

    @unittest.skipUnless(_has_cv_stack(), "Requires numpy/cv2/PIL runtime stack")
    def test_fft_double_compression_copy_move_runtime_execution(self) -> None:
        import numpy as np
        from PIL import Image

        from app.forensic.copy_move_detector import run_copy_move_analysis
        from app.forensic.double_compression import run_double_compression_analysis
        from app.forensic.fft_analyzer import run_fft_frequency_analysis

        rng = np.random.default_rng(7)
        canvas = rng.integers(30, 220, size=(256, 256, 3), dtype=np.uint8)
        canvas[20:100, 140:220] = canvas[20:100, 20:100]

        fft_sum, fft_map = run_fft_frequency_analysis(canvas)
        self.assertEqual(fft_sum["status"], "completed")
        self.assertEqual(fft_map.shape, canvas.shape)

        cm_sum, cm_map = run_copy_move_analysis(canvas)
        self.assertEqual(cm_sum["status"], "completed")
        self.assertEqual(cm_map.shape, canvas.shape)

        buf = io.BytesIO()
        Image.fromarray(canvas, mode="RGB").save(buf, format="JPEG", quality=82)
        dc_sum, dc_map = run_double_compression_analysis(buf.getvalue())
        self.assertEqual(dc_sum["status"], "completed")
        self.assertEqual(dc_map.ndim, 3)


if __name__ == "__main__":
    unittest.main()
