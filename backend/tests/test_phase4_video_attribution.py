"""Phase 4 tests: Video Origin & Tool Attribution Engine."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.attribution.c2pa_verifier import C2PA_JUMBF_UUID
from app.attribution.image_attribution import (
    MSG_AI_NOT_DETECTED_NO_TOOL,
    MSG_AI_TOOL_UNKNOWN,
    MSG_EDITOR_UNKNOWN,
)
from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
)
from app.attribution.video_attribution import (
    VideoAttributionValidationError,
    analyze_video_attribution,
)


def _mock_video_analysis(
    *,
    ai_pred: str = "real",
    ai_conf: float = 0.88,
    manip_pred: str = "original",
    manip_conf: float = 0.90,
    num_frames: int = 4,
) -> Dict[str, Any]:
    frames: List[Dict[str, Any]] = []
    for idx in range(1, num_frames + 1):
        frames.append(
            {
                "frame_number": idx,
                "timestamp_seconds": float(idx - 1),
                "timestamp_formatted": f"00:0{idx - 1}",
                "ai_detection": {
                    "status": "completed",
                    "predicted_class": ai_pred,
                    "confidence": ai_conf,
                },
                "manipulation_detection": {
                    "status": "completed",
                    "predicted_class": manip_pred,
                    "confidence": manip_conf,
                },
                "forensic_findings": {"ela_mean": 3.5},
                "overall_assessment": {
                    "label": "Low Risk" if ai_pred == "real" and manip_pred == "original" else "High Risk",
                    "suspicious_indicator_present": ai_pred != "real" or manip_pred != "original",
                },
                "suspicious_indicator": ai_pred != "real" or manip_pred != "original",
                "status": "completed",
            }
        )
    return {
        "analysis_id": "mock-video-001",
        "media_type": "video",
        "status": "completed",
        "video_information": {
            "filename": "clip.mp4",
            "video_format": "MP4",
            "duration_seconds": 4.0,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "resolution": "1280x720",
            "total_frames": 120,
            "file_size_bytes": 4096,
            "codec": "h264",
        },
        "analysis_summary": {
            "frames_extracted": num_frames,
            "frames_analyzed": num_frames,
            "failed_frames": 0,
            "suspicious_frames": num_frames if (ai_pred != "real" or manip_pred != "original") else 0,
            "suspicious_ratio": 1.0 if (ai_pred != "real" or manip_pred != "original") else 0.0,
            "sample_interval_seconds": 1.0,
            "overall_assessment": "Test Summary",
        },
        "overall_assessment": {"label": "Test", "suspicious_indicator_present": ai_pred != "real"},
        "frame_results": frames,
        "limitations": [],
    }


def _mock_ffprobe(
    *,
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    format_tags: Optional[Dict[str, str]] = None,
    video_tags: Optional[Dict[str, str]] = None,
    audio_tags: Optional[Dict[str, str]] = None,
    include_audio: bool = True,
) -> Dict[str, Any]:
    streams: List[Dict[str, Any]] = [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "codec_long_name": "H.264 / AVC",
            "codec_tag_string": "avc1",
            "width": 1280,
            "height": 720,
            "r_frame_rate": "30/1",
            "pix_fmt": "yuv420p",
            "bit_rate": "2400000",
            "tags": video_tags or {},
        }
    ]
    if include_audio:
        streams.append(
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "codec_long_name": "AAC (Advanced Audio Coding)",
                "sample_rate": "48000",
                "channels": 2,
                "channel_layout": "stereo",
                "bit_rate": "192000",
                "tags": audio_tags or {},
            }
        )
    return {
        "format": {
            "format_name": format_name,
            "duration": "4.0",
            "bit_rate": "2600000",
            "tags": format_tags or {},
        },
        "streams": streams,
    }


def _build_minimal_mp4_bytes(*, xmp_xml: Optional[str] = None, include_c2pa: bool = False) -> bytes:
    ftyp = struct.pack(">I", 20) + b"ftypisom" + struct.pack(">I", 512) + b"isom"
    chunks = [ftyp]
    if include_c2pa:
        uuid_payload = C2PA_JUMBF_UUID + b"c2pa manifest placeholder"
        chunks.append(struct.pack(">I", 8 + len(uuid_payload)) + b"uuid" + uuid_payload)
    if xmp_xml:
        raw_xmp = xmp_xml.encode("utf-8")
        chunks.append(struct.pack(">I", 8 + len(raw_xmp)) + b"uuid" + raw_xmp)
    mdat = b"\x00\x00\x00\x10mdat" + (b"\x00" * 8)
    chunks.append(mdat)
    return b"".join(chunks)


class TestPhase4VideoAttribution(unittest.TestCase):
    """Verify Phase 4 Video Attribution Engine across all 5 formats and evidence cases."""

    def test_rejects_empty_and_unsupported_video_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            empty_mp4 = tmp_dir / "empty.mp4"
            empty_mp4.write_bytes(b"")
            with self.assertRaises(VideoAttributionValidationError):
                analyze_video_attribution(empty_mp4, original_filename="empty.mp4")

            bad_ext = tmp_dir / "anim.gif"
            bad_ext.write_bytes(b"GIF89a123456")
            with self.assertRaises(VideoAttributionValidationError):
                analyze_video_attribution(bad_ext, original_filename="anim.gif")

    def test_supports_all_five_video_containers_and_separates_streams(self) -> None:
        extensions = (".mp4", ".avi", ".mov", ".mkv", ".webm")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for ext in extensions:
                vid_path = tmp_dir / f"sample{ext}"
                vid_path.write_bytes(_build_minimal_mp4_bytes())
                res = analyze_video_attribution(
                    vid_path,
                    original_filename=f"sample{ext}",
                    existing_analysis=_mock_video_analysis(ai_pred="real", manip_pred="original"),
                    ffprobe_output=_mock_ffprobe(format_name=ext.lstrip("."), include_audio=(ext != ".avi")),
                )
                self.assertEqual(res["media_type"], "video")
                self.assertEqual(res["metadata_investigation"]["container_format"], ext.lstrip(".").upper())
                self.assertTrue(res["metadata_investigation"]["video_stream"]["present"])
                self.assertEqual(
                    res["metadata_investigation"]["audio_stream"]["present"],
                    ext != ".avi",
                )
                self.assertEqual(res["media_classification"]["classification"], "Real / Human-created")
                self.assertEqual(res["ai_generation_attribution"]["summary"], MSG_AI_NOT_DETECTED_NO_TOOL)

    def test_never_guesses_video_tool_or_editor_from_filename_when_metadata_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "sora-veo-runway-capcut-edit.mp4"
            vid_path.write_bytes(_build_minimal_mp4_bytes())
            res = analyze_video_attribution(
                vid_path,
                original_filename="sora-veo-runway-capcut-edit.mp4",
                existing_analysis=_mock_video_analysis(ai_pred="ai_generated", ai_conf=0.92),
                ffprobe_output=_mock_ffprobe(
                    format_tags={"encoder": "Lavf60.16.100"},
                    video_tags={"language": "und"},
                ),
            )
            self.assertEqual(res["media_classification"]["classification"], "AI-generated")
            self.assertEqual(res["ai_generation_attribution"]["tool"], "Unknown")
            self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
            self.assertEqual(res["ai_generation_attribution"]["summary"], MSG_AI_TOOL_UNKNOWN)

            self.assertEqual(res["editing_application_attribution"]["application"], "Unknown")
            self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
            self.assertEqual(res["editing_application_attribution"]["summary"], MSG_EDITOR_UNKNOWN)

    def test_identifies_runway_and_premiere_from_container_and_xmp_metadata(self) -> None:
        xmp_packet = (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
            'xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
            '<rdf:Description '
            'xmp:CreatorTool="Adobe Premiere Pro 24.5 (Windows)" '
            'iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
            "</rdf:RDF></x:xmpmeta>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "scene.mp4"
            vid_path.write_bytes(_build_minimal_mp4_bytes(xmp_xml=xmp_packet))
            res = analyze_video_attribution(
                vid_path,
                original_filename="scene.mp4",
                existing_analysis=_mock_video_analysis(
                    ai_pred="ai_generated",
                    ai_conf=0.89,
                    manip_pred="manipulated",
                    manip_conf=0.77,
                ),
                ffprobe_output=_mock_ffprobe(
                    format_tags={"comment": "Generated with Runway Gen-3 Alpha"},
                ),
            )
            self.assertEqual(res["media_classification"]["classification"], "AI-generated and manipulated")
            self.assertEqual(res["ai_generation_attribution"]["tool"], "Runway")
            self.assertEqual(
                res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
            )
            self.assertEqual(res["editing_application_attribution"]["application"], "Adobe Premiere Pro")
            self.assertEqual(
                res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
            )
            self.assertIn("does not independently prove", res["editing_application_attribution"]["caveat"])

    def test_verified_c2pa_and_tampered_c2pa_on_mp4(self) -> None:
        def _valid_video_c2pa(**_kwargs):
            return {
                "active_manifest": "urn:uuid:sora-video-1",
                "validation_status": [],
                "manifests": {
                    "urn:uuid:sora-video-1": {
                        "claim_generator": "OpenAI Sora",
                        "signature_info": {"issuer": "OpenAI"},
                        "assertions": [
                            {
                                "label": "c2pa.actions",
                                "data": {
                                    "actions": [
                                        {
                                            "action": "c2pa.created",
                                            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                                            "softwareAgent": "OpenAI Sora",
                                        },
                                        {
                                            "action": "c2pa.edited",
                                            "softwareAgent": "DaVinci Resolve 19",
                                        },
                                    ]
                                },
                            }
                        ],
                    }
                },
            }

        def _tampered_video_c2pa(**_kwargs):
            return {
                "active_manifest": "urn:uuid:sora-video-bad",
                "validation_status": [{"code": "assertion.dataHash.mismatch"}],
                "manifests": {
                    "urn:uuid:sora-video-bad": {
                        "claim_generator": "Google Veo 2",
                        "signature_info": {"issuer": "Google"},
                        "assertions": [],
                    }
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "signed_clip.mp4"
            vid_path.write_bytes(_build_minimal_mp4_bytes(include_c2pa=True))

            ok_res = analyze_video_attribution(
                vid_path,
                original_filename="signed_clip.mp4",
                existing_analysis=_mock_video_analysis(ai_pred="ai_generated", ai_conf=0.95),
                ffprobe_output=_mock_ffprobe(),
                c2pa_reader_factory=_valid_video_c2pa,
            )
            self.assertEqual(ok_res["c2pa_verification"]["status"], "VERIFIED")
            self.assertEqual(ok_res["ai_generation_attribution"]["tool"], "OpenAI Sora")
            self.assertEqual(ok_res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)
            self.assertEqual(ok_res["editing_application_attribution"]["application"], "DaVinci Resolve")
            self.assertEqual(
                ok_res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED
            )

            bad_res = analyze_video_attribution(
                vid_path,
                original_filename="signed_clip.mp4",
                existing_analysis=_mock_video_analysis(ai_pred="ai_generated", ai_conf=0.91),
                ffprobe_output=_mock_ffprobe(),
                c2pa_reader_factory=_tampered_video_c2pa,
            )
            self.assertEqual(bad_res["c2pa_verification"]["status"], "INVALID")
            self.assertFalse(bad_res["c2pa_verification"]["verified"])
            self.assertEqual(bad_res["provenance_analysis"]["provenance_status"], "INVALID")
            self.assertEqual(bad_res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)

    def test_real_video_edited_in_capcut_stays_real_with_editor_metadata_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "vlog.mov"
            vid_path.write_bytes(_build_minimal_mp4_bytes())
            res = analyze_video_attribution(
                vid_path,
                original_filename="vlog.mov",
                existing_analysis=_mock_video_analysis(ai_pred="real", ai_conf=0.93, manip_pred="original"),
                ffprobe_output=_mock_ffprobe(
                    format_name="mov",
                    format_tags={"software": "CapCut 4.2", "encoder": "CapCut"},
                ),
            )
            self.assertEqual(res["media_classification"]["classification"], "Real / Human-created")
            self.assertEqual(res["ai_generation_attribution"]["tool"], "Unknown")
            self.assertEqual(res["editing_application_attribution"]["application"], "CapCut")
            self.assertEqual(
                res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
            )


if __name__ == "__main__":
    unittest.main()
