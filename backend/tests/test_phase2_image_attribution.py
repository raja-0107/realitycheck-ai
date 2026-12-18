"""Phase 2 tests: Metadata extraction (EXIF/XMP/PNG/WebP/C2PA markers) & Image Attribution."""

from __future__ import annotations

import struct
import sys
import unittest
import zlib
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.attribution.image_attribution import (
    MSG_AI_TOOL_UNKNOWN,
    MSG_EDITOR_UNKNOWN,
    analyze_image_attribution,
)
from app.attribution.metadata_extractor import extract_image_metadata
from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _build_minimal_png(
    text_chunks: dict[str, str] | None = None,
    xmp_xml: str | None = None,
    extra_chunks: list[tuple[bytes, bytes]] | None = None,
) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
    raw_scanline = b"\x00" + b"\x80\x80\x80" * 64
    idat_data = zlib.compress(raw_scanline * 64)
    chunks = [
        b"\x89PNG\r\n\x1a\n",
        _png_chunk(b"IHDR", ihdr_data),
    ]
    if text_chunks:
        for k, v in text_chunks.items():
            chunks.append(_png_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")))
    if xmp_xml:
        payload = b"XML:com.adobe.xmp\x00\x00\x00\x00\x00" + xmp_xml.encode("utf-8")
        chunks.append(_png_chunk(b"iTXt", payload))
    if extra_chunks:
        for ctype, cdata in extra_chunks:
            chunks.append(_png_chunk(ctype, cdata))
    chunks.append(_png_chunk(b"IDAT", idat_data))
    chunks.append(_png_chunk(b"IEND", b""))
    return b"".join(chunks)


def _build_minimal_tiff_exif(tags: dict[int, str]) -> bytes:
    # Little-endian TIFF header + IFD0 entries + ASCII string pool
    count = len(tags)
    ifd_offset = 8
    data_offset = ifd_offset + 2 + count * 12 + 4
    ifd_entries = bytearray()
    string_pool = bytearray()

    for tag_id, val in sorted(tags.items()):
        raw = val.encode("utf-8") + b"\x00"
        if len(raw) <= 4:
            padded = raw.ljust(4, b"\x00")
            val_field = struct.unpack("<I", padded)[0]
        else:
            val_field = data_offset + len(string_pool)
            string_pool.extend(raw)
        ifd_entries.extend(struct.pack("<HHII", tag_id, 2, len(raw), val_field))

    return (
        b"II"
        + struct.pack("<HI", 42, ifd_offset)
        + struct.pack("<H", count)
        + bytes(ifd_entries)
        + struct.pack("<I", 0)
        + bytes(string_pool)
    )


def _jpeg_segment(marker: int, payload: bytes) -> bytes:
    return b"\xff" + bytes([marker]) + struct.pack(">H", len(payload) + 2) + payload


def _build_minimal_jpeg(
    exif_tags: dict[int, str] | None = None,
    xmp_xml: str | None = None,
    include_c2pa_app11: bool = False,
) -> bytes:
    parts = [b"\xff\xd8"]
    if exif_tags:
        tiff = _build_minimal_tiff_exif(exif_tags)
        parts.append(_jpeg_segment(0xE1, b"Exif\x00\x00" + tiff))
    if xmp_xml:
        parts.append(
            _jpeg_segment(0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8"))
        )
    if include_c2pa_app11:
        parts.append(_jpeg_segment(0xEB, b"JP\x00\x01jumbc2pa-manifest-placeholder"))
    parts.append(b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\xd2\xcf\x20\xff\xd9")
    return b"".join(parts)


def _mock_existing_analysis(
    ai_pred: str = "real",
    ai_conf: float = 0.85,
    manip_pred: str = "authentic",
    manip_conf: float = 0.90,
    ela_level: str = "low",
    noise_level: str = "low",
) -> dict:
    return {
        "analysis_id": "test-attr-01",
        "media_type": "image",
        "status": "completed",
        "file_information": {
            "filename": "sample.png",
            "format": "PNG",
            "width": 64,
            "height": 64,
            "file_size_bytes": 512,
        },
        "ai_detection": {
            "model": "EfficientNet-B0",
            "status": "completed",
            "predicted_class": ai_pred,
            "confidence": ai_conf,
        },
        "manipulation_detection": {
            "model": "Image Manipulation Classifier",
            "status": "completed",
            "predicted_class": manip_pred,
            "confidence": manip_conf,
        },
        "forensic_analysis": {
            "ela": {"status": "completed", "indicator_level": ela_level},
            "noise_analysis": {"status": "completed", "indicator_level": noise_level},
            "jpeg_analysis": {"status": "completed"},
        },
        "overall_assessment": {"label": "Test"},
    }


class TestPhase2ImageAttribution(unittest.TestCase):
    """Verify metadata extraction and evidence-based image attribution rules."""

    def test_original_camera_photo_has_unknown_tools(self) -> None:
        jpg = _build_minimal_jpeg(
            exif_tags={0x010F: "Canon", 0x0110: "EOS R6", 0x9003: "2026:11:10 12:00:00"}
        )
        res = analyze_image_attribution(
            jpg,
            filename="IMG_1001.jpg",
            existing_analysis=_mock_existing_analysis(ai_pred="real", manip_pred="authentic"),
        )
        self.assertEqual(res["media_classification"]["classification"], "Real / Human-created")
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Unknown")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["editing_application_attribution"]["application"], "Unknown")
        self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["metadata_investigation"]["exif_fields"]["Make"], "Canon")
        self.assertEqual(res["metadata_investigation"]["exif_fields"]["Model"], "EOS R6")

    def test_stable_diffusion_png_parameters_identified(self) -> None:
        png = _build_minimal_png(
            text_chunks={
                "parameters": (
                    "a cinematic mountain lake at sunrise\n"
                    "Negative prompt: blurry, watermark\n"
                    "Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 12345, Model hash: abcd1234"
                )
            }
        )
        res = analyze_image_attribution(
            png,
            filename="render.png",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.93),
        )
        self.assertEqual(res["media_classification"]["classification"], "AI-generated")
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Stable Diffusion")
        self.assertEqual(
            res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
        )

    def test_flux_comfyui_png_identified(self) -> None:
        png = _build_minimal_png(
            text_chunks={
                "prompt": '{"1": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5}}, "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors"}}}'
            }
        )
        res = analyze_image_attribution(
            png,
            filename="output_001.png",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.91),
        )
        self.assertEqual(res["ai_generation_attribution"]["tool"], "FLUX")
        self.assertEqual(
            res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
        )

    def test_midjourney_png_description_identified(self) -> None:
        png = _build_minimal_png(
            text_chunks={"Description": "cyberpunk street market --v 6.1 --ar 16:9 --stylize 250"}
        )
        res = analyze_image_attribution(
            png,
            filename="mj_grid.png",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.94),
        )
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Midjourney")

    def test_gemini_and_photoshop_xmp_metadata_attribution(self) -> None:
        xmp = """<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
        <x:xmpmeta xmlns:x="adobe:ns:meta/">
          <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
                   xmlns:xmp="http://ns.adobe.com/xap/1.0/"
                   xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
                   xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">
            <rdf:Description
                xmp:CreatorTool="Adobe Photoshop 2026 (Windows)"
                photoshop:Credit="Made with Google AI (Gemini)"
                iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>
          </rdf:RDF>
        </x:xmpmeta>"""
        jpg = _build_minimal_jpeg(
            exif_tags={0x0131: "Adobe Photoshop 2026"},
            xmp_xml=xmp,
            include_c2pa_app11=True,
        )
        res = analyze_image_attribution(
            jpg,
            filename="edited_ai.jpg",
            existing_analysis=_mock_existing_analysis(
                ai_pred="ai_generated",
                ai_conf=0.89,
                manip_pred="manipulated",
                manip_conf=0.84,
            ),
        )
        self.assertEqual(res["media_classification"]["classification"], "AI-generated and manipulated")
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Google Gemini")
        self.assertEqual(
            res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
        )
        self.assertEqual(res["editing_application_attribution"]["application"], "Adobe Photoshop")
        self.assertEqual(
            res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
        )
        self.assertIn(
            "does not independently prove",
            res["editing_application_attribution"]["caveat"],
        )
        self.assertEqual(res["c2pa_verification"]["status"], "UNVERIFIED_MANIFEST")

    def test_ai_image_without_metadata_never_guesses_tool(self) -> None:
        png = _build_minimal_png()
        res = analyze_image_attribution(
            png,
            filename="chatgpt-photoshop-export.png",  # Filename alone must NOT trigger tool/editor match
            existing_analysis=_mock_existing_analysis(
                ai_pred="ai_generated",
                ai_conf=0.95,
                manip_pred="manipulated",
                manip_conf=0.82,
                ela_level="elevated",
                noise_level="elevated",
            ),
        )
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Unknown")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["ai_generation_attribution"]["summary"], MSG_AI_TOOL_UNKNOWN)
        self.assertEqual(res["editing_application_attribution"]["application"], "Unknown")
        self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["editing_application_attribution"]["summary"], MSG_EDITOR_UNKNOWN)

    def test_webp_xmp_editor_extraction(self) -> None:
        xmp_bytes = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><rdf:Description xmp:CreatorTool="Canva"/></rdf:RDF></x:xmpmeta>'
        chunk = b"XMP " + struct.pack("<I", len(xmp_bytes)) + xmp_bytes + (b"\x00" if len(xmp_bytes) % 2 else b"")
        vp8x = b"VP8X" + struct.pack("<I", 10) + b"\x04\x00\x00\x00\x3f\x00\x00\x3f\x00\x00"
        body = b"WEBP" + vp8x + chunk
        webp = b"RIFF" + struct.pack("<I", len(body)) + body

        meta = extract_image_metadata(webp, filename="poster.webp")
        self.assertEqual(meta["container_format"], "WEBP")
        self.assertTrue(meta["xmp_present"])
        self.assertIn("Canva", meta["xmp_summary"]["creator_tools"])

        res = analyze_image_attribution(
            webp,
            filename="poster.webp",
            existing_analysis=_mock_existing_analysis(manip_pred="manipulated", manip_conf=0.77),
        )
        self.assertEqual(res["editing_application_attribution"]["application"], "Canva")
        self.assertEqual(
            res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
        )


if __name__ == "__main__":
    unittest.main()
