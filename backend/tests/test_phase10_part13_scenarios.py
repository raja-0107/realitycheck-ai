"""Phase 10: Comprehensive End-to-End Verification across all 15 Part 13 scenarios."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List

from app.attribution import (
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
    analyze_audio_attribution,
    analyze_image_attribution,
    analyze_video_attribution,
    build_attribution_report_data,
)
from app.database.db import init_db
from app.database.repository import (
    create_user,
    get_attribution_investigation,
    list_attribution_history,
    save_attribution_investigation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _build_png(text_chunks: Dict[str, str] | None = None) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
    chunks = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    if text_chunks:
        for k, v in text_chunks.items():
            chunks.append(_png_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")))
    chunks.append(_png_chunk(b"IEND", b""))
    return b"".join(chunks)


def _build_jpeg_with_xmp(xmp_xml: str | None = None) -> bytes:
    parts = [b"\xff\xd8"]
    if xmp_xml:
        payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
        parts.append(b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload)
    parts.append(b"\xff\xd9")
    return b"".join(parts)


def _build_id3v2_mp3(frames: Dict[str, str]) -> bytes:
    body = bytearray()
    for fid, text in frames.items():
        payload = b"\x03" + text.encode("utf-8")
        body.extend(fid.encode("ascii") + struct.pack(">I", len(payload)) + b"\x00\x00" + payload)
    n = len(body)
    syncsafe = bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])
    return b"ID3\x04\x00\x00" + syncsafe + bytes(body) + b"\xff\xfb\x90\x00" + b"\x00" * 64


def _build_wav_with_info(tags: Dict[str, str]) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    list_body = bytearray(b"INFO")
    for k, v in tags.items():
        enc = v.encode("utf-8") + b"\x00"
        if len(enc) % 2:
            enc += b"\x00"
        list_body.extend(k.encode("ascii")[:4].ljust(4, b" ") + struct.pack("<I", len(enc)) + enc)
    riff_content = (
        b"WAVEfmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", 4)
        + b"\x00\x00\x00\x00"
        + b"LIST"
        + struct.pack("<I", len(list_body))
        + bytes(list_body)
    )
    return b"RIFF" + struct.pack("<I", len(riff_content)) + riff_content


def _fake_c2pa_reader_verified(ai_tool: str = "ChatGPT / GPT-4o", editor: str | None = None):
    def _factory(**_kwargs: Any) -> Dict[str, Any]:
        actions: List[Dict[str, Any]] = [
            {
                "action": "c2pa.created",
                "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                "softwareAgent": ai_tool,
            }
        ]
        if editor:
            actions.append({"action": "c2pa.edited", "softwareAgent": editor})
        return {
            "active_manifest": "m1",
            "validation_status": [],
            "manifests": {
                "m1": {
                    "claim_generator": ai_tool,
                    "signature_info": {"issuer": "Truepic Inc."},
                    "assertions": [{"label": "c2pa.actions", "data": {"actions": actions}}],
                }
            },
        }

    return _factory


def _fake_c2pa_reader_tampered():
    def _factory(**_kwargs: Any) -> Dict[str, Any]:
        return {
            "active_manifest": "m_bad",
            "validation_status": [
                {"code": "assertion.hashedURI.mismatch", "explanation": "Hash mismatch"}
            ],
            "manifests": {
                "m_bad": {
                    "claim_generator": "Adobe Firefly",
                    "assertions": [{"label": "c2pa.actions", "data": {"actions": []}}],
                }
            },
        }

    return _factory


def _img_ml_payload(
    filename: str = "sample.jpg",
    ai_cls: str = "Real",
    ai_conf: float = 0.92,
    man_cls: str = "Unmanipulated",
    man_conf: float = 0.90,
    ela_level: str = "low",
    noise_level: str = "low",
) -> Dict[str, Any]:
    return {
        "analysis_id": "img_test",
        "media_type": "image",
        "status": "completed",
        "file_information": {"filename": filename, "format": "JPEG", "width": 512, "height": 512, "file_size_bytes": 1024},
        "ai_detection": {"model": "EfficientNet-B0", "predicted_class": ai_cls, "confidence": ai_conf, "status": "completed"},
        "manipulation_detection": {"model": "Image Manipulation Classifier", "predicted_class": man_cls, "confidence": man_conf, "status": "completed"},
        "forensic_analysis": {
            "ela": {"indicator_level": ela_level},
            "noise_analysis": {"indicator_level": noise_level},
        },
        "overall_assessment": {"label": ai_cls},
    }


def _video_ml_payload(
    filename: str = "clip.mp4",
    ai_cls: str = "Real",
    ai_conf: float = 0.90,
    man_cls: str = "Unmanipulated",
    man_conf: float = 0.88,
    frames_count: int = 3,
) -> Dict[str, Any]:
    frames = [
        {
            "frame_number": i + 1,
            "status": "completed",
            "ai_detection": {"status": "completed", "predicted_class": ai_cls, "confidence": ai_conf},
            "manipulation_detection": {"status": "completed", "predicted_class": man_cls, "confidence": man_conf},
        }
        for i in range(frames_count)
    ]
    return {
        "analysis_id": "vid_test",
        "media_type": "video",
        "status": "completed",
        "video_information": {"filename": filename, "video_format": "MP4", "resolution": "1280x720", "fps": 30.0},
        "analysis_summary": {"frames_analyzed": frames_count, "suspicious_frames": 0, "overall_assessment": ai_cls},
        "frame_results": frames,
    }


class TestPhase10Part13Scenarios(unittest.TestCase):
    def test_01_authentic_real_camera_photo(self) -> None:
        jpg = _build_jpeg_with_xmp(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/">'
            "<tiff:Make>Canon</tiff:Make><tiff:Model>Canon EOS R5</tiff:Model>"
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        )
        res = analyze_image_attribution(jpg, filename="canon_r5_photo.jpg", existing_analysis=_img_ml_payload("canon_r5_photo.jpg"))
        self.assertEqual(res["media_classification"]["classification"], "Real / Human-created")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)

    def test_02_ai_image_with_verified_c2pa_provenance(self) -> None:
        png = _build_png()
        res = analyze_image_attribution(
            png,
            filename="generated.png",
            existing_analysis=_img_ml_payload("generated.png", ai_cls="AI-Generated", ai_conf=0.95),
            c2pa_reader_factory=_fake_c2pa_reader_verified("OpenAI / ChatGPT"),
        )
        self.assertEqual(res["media_classification"]["classification"], "AI-generated")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)
        self.assertIn("ChatGPT", res["ai_generation_attribution"]["tool"])
        self.assertEqual(res["provenance_analysis"]["provenance_status"], "VERIFIED")

    def test_03_ai_image_metadata_match_only(self) -> None:
        png = _build_png(
            {
                "parameters": "cyberpunk street\nSteps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Model: sd_xl_base_1.0"
            }
        )
        res = analyze_image_attribution(
            png,
            filename="sdxl_render.png",
            existing_analysis=_img_ml_payload("sdxl_render.png", ai_cls="AI-Generated", ai_conf=0.89),
        )
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Stable Diffusion")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH)
        self.assertEqual(res["provenance_analysis"]["provenance_status"], "METADATA_ONLY")

    def test_04_ai_image_stripped_metadata_never_guesses_tool(self) -> None:
        jpg = _build_jpeg_with_xmp()
        res = analyze_image_attribution(
            jpg,
            filename="chatgpt_midjourney_gemini_guess_bait.jpg",
            existing_analysis=_img_ml_payload("chatgpt_midjourney_gemini_guess_bait.jpg", ai_cls="AI-Generated", ai_conf=0.96),
        )
        self.assertEqual(res["media_classification"]["classification"], "AI-generated")
        self.assertEqual(res["ai_generation_attribution"]["tool"], "Unknown")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(
            res["ai_generation_attribution"]["summary"],
            "AI-generated media detected, but the exact generation tool could not be verified.",
        )

    def test_05_real_photo_edited_in_photoshop_distinguishes_metadata_from_tampering(self) -> None:
        jpg = _build_jpeg_with_xmp(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:CreatorTool>Adobe Photoshop 25.4 (Macintosh)</xmp:CreatorTool>'
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        )
        res = analyze_image_attribution(
            jpg,
            filename="portrait.jpg",
            existing_analysis=_img_ml_payload("portrait.jpg", ai_cls="Real", ai_conf=0.93, man_cls="Unmanipulated", man_conf=0.88),
        )
        self.assertEqual(res["media_classification"]["classification"], "Real / Human-created")
        self.assertEqual(res["editing_application_attribution"]["application"], "Adobe Photoshop")
        self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH)
        self.assertIn("does not independently prove", res["editing_application_attribution"]["caveat"])

    def test_06_ai_generated_and_manipulated_image(self) -> None:
        jpg = _build_jpeg_with_xmp(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:CreatorTool>Canva</xmp:CreatorTool>'
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        )
        res = analyze_image_attribution(
            jpg,
            filename="composite.jpg",
            existing_analysis=_img_ml_payload("composite.jpg", ai_cls="AI-Generated", ai_conf=0.87, man_cls="Manipulated", man_conf=0.84),
        )
        self.assertEqual(res["media_classification"]["classification"], "AI-generated and manipulated")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["editing_application_attribution"]["application"], "Canva")

    def test_07_visual_manipulation_without_metadata_never_guesses_photoshop(self) -> None:
        jpg = _build_jpeg_with_xmp()
        res = analyze_image_attribution(
            jpg,
            filename="photoshop_tampered_no_exif.jpg",
            existing_analysis=_img_ml_payload(
                "photoshop_tampered_no_exif.jpg",
                ai_cls="Real",
                ai_conf=0.90,
                man_cls="Manipulated",
                man_conf=0.91,
                ela_level="elevated",
                noise_level="elevated",
            ),
        )
        self.assertEqual(res["media_classification"]["classification"], "Manipulated")
        self.assertEqual(res["editing_application_attribution"]["application"], "Unknown")
        self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(
            res["editing_application_attribution"]["summary"],
            "Editing application could not be identified from the available evidence.",
        )

    def test_08_tampered_c2pa_manifest_rejected_with_integrity_warning(self) -> None:
        png = _build_png()
        res = analyze_image_attribution(
            png,
            filename="tampered_c2pa.png",
            existing_analysis=_img_ml_payload("tampered_c2pa.png", ai_cls="AI-Generated", ai_conf=0.88),
            c2pa_reader_factory=_fake_c2pa_reader_tampered(),
        )
        self.assertFalse(res["c2pa_verification"]["verified"])
        self.assertTrue(res["provenance_analysis"]["c2pa_tampered_or_invalid"])
        self.assertNotEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)
        self.assertTrue(res["evidence_correlation"]["media_manipulation_assessment"]["c2pa_integrity_warning"])

    def test_09_ai_generated_video_with_runway_metadata_and_stream_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "runway.mp4"
            mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
            ffprobe = {
                "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "tags": {"comment": "Generated with Runway Gen-3 Alpha"}},
                "streams": [
                    {"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 720, "r_frame_rate": "24/1"},
                    {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
                ],
            }
            res = analyze_video_attribution(
                mp4,
                original_filename="runway.mp4",
                ffprobe_output=ffprobe,
                existing_analysis=_video_ml_payload("runway.mp4", ai_cls="AI-Generated", ai_conf=0.92),
            )
            self.assertEqual(res["ai_generation_attribution"]["tool"], "Runway")
            self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH)
            self.assertTrue(res["metadata_investigation"]["video_stream"]["present"])
            self.assertTrue(res["metadata_investigation"]["audio_stream"]["present"])

    def test_10_real_video_edited_in_capcut_and_never_guessed_without_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "capcut_bait.mp4"
            mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

            # Without tags -> UNKNOWN
            no_tag_ffprobe = {
                "format": {"format_name": "mp4", "tags": {"encoder": "Lavf60.3.100"}},
                "streams": [{"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920}],
            }
            res_unknown = analyze_video_attribution(
                mp4,
                original_filename="capcut_bait.mp4",
                ffprobe_output=no_tag_ffprobe,
                existing_analysis=_video_ml_payload("capcut_bait.mp4", ai_cls="Real", ai_conf=0.90),
            )
            self.assertEqual(res_unknown["editing_application_attribution"]["application"], "Unknown")
            self.assertEqual(res_unknown["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)

            # With CapCut metadata -> METADATA MATCH
            capcut_ffprobe = {
                "format": {"format_name": "mp4", "tags": {"encoder": "CapCut 4.1.0", "com.apple.quicktime.software": "CapCut"}},
                "streams": [{"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920}],
            }
            res_capcut = analyze_video_attribution(
                mp4,
                original_filename="edited.mp4",
                ffprobe_output=capcut_ffprobe,
                existing_analysis=_video_ml_payload("edited.mp4", ai_cls="Real", ai_conf=0.90),
            )
            self.assertEqual(res_capcut["editing_application_attribution"]["application"], "CapCut")
            self.assertEqual(res_capcut["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH)

    def test_11_all_five_video_formats_accepted_and_invalid_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("mp4", "avi", "mov", "mkv", "webm"):
                vid = Path(tmp) / f"sample.{ext}"
                vid.write_bytes(b"\x00" * 64)
                res = analyze_video_attribution(
                    vid,
                    original_filename=f"sample.{ext}",
                    ffprobe_output={"format": {"format_name": ext, "tags": {}}, "streams": []},
                    existing_analysis=_video_ml_payload(f"sample.{ext}"),
                )
                self.assertEqual(res["media_type"], "video")

            bad = Path(tmp) / "bad.flv"
            bad.write_bytes(b"FLV\x01")
            from app.attribution.video_attribution import VideoAttributionValidationError

            with self.assertRaises(VideoAttributionValidationError):
                analyze_video_attribution(bad, original_filename="bad.flv")

    def test_12_ai_audio_elevenlabs_vs_stripped_never_invents_scores_or_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp3_el = Path(tmp) / "voice.mp3"
            mp3_el.write_bytes(_build_id3v2_mp3({"TENC": "ElevenLabs Voice Synthesizer", "TSSE": "ElevenLabs v2"}))
            res_el = analyze_audio_attribution(
                mp3_el,
                original_filename="voice.mp3",
                ffprobe_output={"format": {"format_name": "mp3", "tags": {}}, "streams": [{"codec_type": "audio", "codec_name": "mp3"}]},
                existing_analysis={
                    "analysis_id": "aud1",
                    "media_type": "audio",
                    "status": "completed",
                    "audio_metadata": {"filename": "voice.mp3", "audio_format": "MP3"},
                    "synthetic_audio_detection": {"status": "unavailable", "predicted_class": None, "confidence": None, "reason": "Weights absent"},
                    "synthetic_speech_detection": {"status": "unavailable", "predicted_class": None, "confidence": None, "reason": "Weights absent"},
                    "noise_analysis": {"indicator_level": "low"},
                    "segments": [],
                },
            )
            self.assertEqual(res_el["ai_generation_attribution"]["tool"], "ElevenLabs")
            self.assertEqual(res_el["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH)
            self.assertIn("proposed_audio_model_module", res_el["media_classification"])

            # Stripped audio flagged by speech detector -> UNKNOWN, exact fallback
            mp3_stripped = Path(tmp) / "suno_elevenlabs_stripped.mp3"
            mp3_stripped.write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 64)
            res_unk = analyze_audio_attribution(
                mp3_stripped,
                original_filename="suno_elevenlabs_stripped.mp3",
                ffprobe_output={"format": {"format_name": "mp3", "tags": {}}, "streams": [{"codec_type": "audio", "codec_name": "mp3"}]},
                existing_analysis={
                    "analysis_id": "aud2",
                    "media_type": "audio",
                    "status": "completed",
                    "audio_metadata": {"filename": "suno_elevenlabs_stripped.mp3", "audio_format": "MP3"},
                    "synthetic_audio_detection": {"status": "completed", "predicted_class": "AI-Generated Audio", "confidence": 0.91},
                    "synthetic_speech_detection": {"status": "unavailable"},
                    "noise_analysis": {"indicator_level": "low"},
                    "segments": [],
                },
            )
            self.assertEqual(res_unk["ai_generation_attribution"]["tool"], "Unknown")
            self.assertEqual(res_unk["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
            self.assertEqual(
                res_unk["ai_generation_attribution"]["summary"],
                "AI-generated media detected, but the exact generation tool could not be verified.",
            )

    def test_13_all_six_audio_formats_and_daw_attribution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "podcast_edit.wav"
            wav.write_bytes(_build_wav_with_info({"ISFT": "Audacity 3.6.0"}))
            res_wav = analyze_audio_attribution(
                wav,
                original_filename="podcast_edit.wav",
                ffprobe_output={"format": {"format_name": "wav", "tags": {}}, "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le"}]},
                existing_analysis={"analysis_id": "aud_wav", "media_type": "audio", "audio_metadata": {"filename": "podcast_edit.wav"}, "synthetic_audio_detection": {"status": "unavailable"}, "synthetic_speech_detection": {"status": "unavailable"}, "noise_analysis": {}, "segments": []},
            )
            self.assertEqual(res_wav["editing_application_attribution"]["application"], "Audacity")
            self.assertEqual(res_wav["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH)

            for ext in ("mp3", "wav", "flac", "m4a", "aac", "ogg"):
                p = Path(tmp) / f"track.{ext}"
                p.write_bytes(b"\x00" * 64)
                res = analyze_audio_attribution(
                    p,
                    original_filename=f"track.{ext}",
                    ffprobe_output={"format": {"format_name": ext, "tags": {}}, "streams": []},
                    existing_analysis={"analysis_id": f"a_{ext}", "media_type": "audio", "audio_metadata": {"filename": f"track.{ext}"}, "synthetic_audio_detection": {"status": "unavailable"}, "synthetic_speech_detection": {"status": "unavailable"}, "noise_analysis": {}, "segments": []},
                )
                self.assertEqual(res["media_type"], "audio")

    def test_14_evidence_correlation_and_groq_guardrails_preserve_scores(self) -> None:
        class _FakeCompletions:
            def create(self, **kwargs: Any) -> Any:
                payload = {
                    "what_was_detected": "AI-generated image without generator metadata.",
                    "what_it_means": "Exact generator is unknown.",
                    "why_it_matters": "Missing provenance limits attribution.",
                    "confidence_explanation": "Original AI score 0.94 preserved.",
                    "origin_attribution_explanation": "No platform tags found.",
                    "editing_tool_explanation": "No editing software tags found.",
                    "provenance_and_c2pa_explanation": "No C2PA credentials present.",
                    "important_evidence": ["AI detector confidence 94.0%"],
                    "overall_assessment": "AI-generated media detected; tool UNKNOWN.",
                    "limitations": ["Metadata stripped during export."],
                    "recommended_next_steps": ["Request original source file."],
                    "overall_risk_level": "High",
                }
                msg = type("_Msg", (), {"content": json.dumps(payload)})()
                choice = type("_Choice", (), {"message": msg})()
                return type("_Resp", (), {"choices": [choice]})()

        fake_factory = lambda _k, _t: type(
            "_Client", (), {"chat": type("_Chat", (), {"completions": _FakeCompletions()})()}
        )()
        jpg = _build_jpeg_with_xmp()
        res = analyze_image_attribution(
            jpg,
            filename="stripped.jpg",
            existing_analysis=_img_ml_payload("stripped.jpg", ai_cls="AI-Generated", ai_conf=0.94),
            include_groq=True,
            groq_api_key="gsk-test-fake-key",
            groq_client_factory=fake_factory,
        )
        self.assertEqual(res["ml_and_forensic_analysis"]["ai_detection"]["confidence"], 0.94)
        self.assertEqual(res["evidence_correlation"]["generation_tool_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
        self.assertEqual(res["groq_attribution_explanation"]["status"], "completed")
        self.assertEqual(res["groq_attribution_explanation"]["provider"], "groq")
        self.assertIn("UNKNOWN", res["groq_attribution_explanation"]["origin_attribution_explanation"])

    def test_15_sqlite_persistence_report_builder_and_project_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "part13.db"
            init_db(db_path)
            create_user("usr_1", "Investigator", "inv@example.com", "pw", db_path=db_path)

            png = _build_png({"Software": "GIMP 2.10"})
            res = analyze_image_attribution(
                png,
                filename="gimp_export.png",
                analysis_id="inv_part13_15",
                existing_analysis=_img_ml_payload("gimp_export.png"),
            )
            save_attribution_investigation("usr_1", res, db_path=db_path)

            loaded = get_attribution_investigation("inv_part13_15", "usr_1", db_path=db_path)
            self.assertIsNotNone(loaded)
            history = list_attribution_history("usr_1", db_path=db_path)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["editing_app"], "GIMP")

            report_data = build_attribution_report_data(loaded["result"])
            self.assertEqual(report_data["investigation_id"], "inv_part13_15")

        # Confirm critical existing files & deployment manifests remain preserved
        for rel in (
            "backend/app/api/analysis_router.py",
            "backend/app/services/image_pipeline.py",
            "backend/app/video_analysis/video_pipeline.py",
            "backend/app/audio_analysis/audio_pipeline.py",
            "backend/requirements.txt",
            ".env.example",
            "package.json",
            "server.ts",
            "vite.config.ts",
            "metadata.json",
            "src/pages/MediaOriginIntelligencePage.tsx",
            "src/components/AttributionResultsView.tsx",
        ):
            self.assertTrue((REPO_ROOT / rel).exists(), f"Missing preserved/expected file: {rel}")


if __name__ == "__main__":
    unittest.main()
