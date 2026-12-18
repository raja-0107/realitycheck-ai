"""Phase 5 tests: Audio Origin & Tool Attribution Engine."""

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

from app.attribution.audio_attribution import (
    AudioAttributionValidationError,
    analyze_audio_attribution,
)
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


def _syncsafe(val: int) -> bytes:
    return bytes(
        [
            (val >> 21) & 0x7F,
            (val >> 14) & 0x7F,
            (val >> 7) & 0x7F,
            val & 0x7F,
        ]
    )


def _build_id3v2_mp3(frames: Dict[str, str], audio_payload: bytes = b"\xff\xfb\x90\x00" + (b"\x00" * 64)) -> bytes:
    body = bytearray()
    for fid, text in frames.items():
        enc_payload = b"\x03" + text.encode("utf-8")
        frame_hdr = fid.encode("latin-1")[:4] + struct.pack(">I", len(enc_payload)) + b"\x00\x00"
        body.extend(frame_hdr)
        body.extend(enc_payload)
    hdr = b"ID3" + bytes([3, 0, 0]) + _syncsafe(len(body))
    return hdr + bytes(body) + audio_payload


def _build_wav_with_info(info_tags: Dict[str, str], extra_chunks: Optional[List[tuple[bytes, bytes]]] = None) -> bytes:
    fmt_chunk = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
    data_chunk = b"data" + struct.pack("<I", 64) + (b"\x00" * 64)

    info_body = bytearray(b"INFO")
    for k, v in info_tags.items():
        raw = v.encode("utf-8") + b"\x00"
        info_body.extend(k.encode("latin-1")[:4] + struct.pack("<I", len(raw)) + raw)
        if len(raw) % 2 == 1:
            info_body.append(0)
    list_chunk = b"LIST" + struct.pack("<I", len(info_body)) + bytes(info_body)

    chunks = bytearray(fmt_chunk + data_chunk + list_chunk)
    for ctype, cdata in (extra_chunks or []):
        chunks.extend(ctype + struct.pack("<I", len(cdata)) + cdata)
        if len(cdata) % 2 == 1:
            chunks.append(0)

    riff_size = 4 + len(chunks)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + bytes(chunks)


def _build_vorbis_comment_bytes(vendor: str, comments: Dict[str, str]) -> bytes:
    vb = vendor.encode("utf-8")
    out = bytearray(struct.pack("<I", len(vb)) + vb + struct.pack("<I", len(comments)))
    for k, v in comments.items():
        entry = f"{k}={v}".encode("utf-8")
        out.extend(struct.pack("<I", len(entry)) + entry)
    return bytes(out)


def _build_flac_with_vorbis(vendor: str, comments: Dict[str, str]) -> bytes:
    streaminfo = b"\x00" * 34
    b0 = bytes([0x00]) + len(streaminfo).to_bytes(3, "big") + streaminfo
    vblock = _build_vorbis_comment_bytes(vendor, comments)
    b1 = bytes([0x84]) + len(vblock).to_bytes(3, "big") + vblock
    return b"fLaC" + b0 + b1 + (b"\xff" * 16)


def _build_ogg_with_vorbis(vendor: str, comments: Dict[str, str]) -> bytes:
    vblock = _build_vorbis_comment_bytes(vendor, comments)
    return b"OggS\x00\x02" + (b"\x00" * 21) + b"\x03vorbis" + vblock


def _mock_audio_analysis(
    *,
    audio_status: str = "unavailable",
    audio_pred: Optional[str] = None,
    audio_conf: Optional[float] = None,
    speech_status: str = "unavailable",
    speech_pred: Optional[str] = None,
    speech_conf: Optional[float] = None,
    elevated_segments: int = 0,
    noise_level: str = "low",
) -> Dict[str, Any]:
    segments: List[Dict[str, Any]] = []
    for idx in range(3):
        segments.append(
            {
                "segment_index": idx,
                "start_seconds": float(idx * 2),
                "end_seconds": float((idx + 1) * 2),
                "indicator": "elevated" if idx < elevated_segments else "nominal",
            }
        )
    return {
        "analysis_id": "mock-audio-001",
        "media_type": "audio",
        "status": "completed",
        "audio_metadata": {
            "filename": "sample.wav",
            "audio_format": "WAV",
            "duration_seconds": 6.0,
            "sample_rate": 16000,
            "channels": 1,
            "codec": "pcm_s16le",
            "bitrate_bps": 256000,
            "file_size_bytes": 1024,
        },
        "spectral_features": {"n_mfcc": 13},
        "noise_analysis": {"indicator_level": noise_level, "noise_floor_dbfs": -48.0},
        "segments": segments,
        "synthetic_audio_detection": {
            "model": "Synthetic Audio Detector (Mel + MFCC CNN)",
            "status": audio_status,
            "predicted_class": audio_pred,
            "confidence": audio_conf,
            "reason": "weights_missing" if audio_status == "unavailable" else None,
        },
        "synthetic_speech_detection": {
            "model": "Synthetic Speech Detector (Mel-CRNN + MFCC)",
            "status": speech_status,
            "predicted_class": speech_pred,
            "confidence": speech_conf,
            "reason": "weights_missing" if speech_status == "unavailable" else None,
        },
        "overall_assessment": {"label": "Test", "suspicious_indicator_present": False},
        "limitations": [],
    }


def _mock_ffprobe_audio(*, codec: str = "mp3", tags: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    return {
        "format": {
            "format_name": codec,
            "duration": "6.0",
            "bit_rate": "192000",
            "tags": tags or {},
        },
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": codec,
                "codec_long_name": f"Audio {codec}",
                "sample_rate": "44100",
                "channels": 2,
                "channel_layout": "stereo",
                "bit_rate": "192000",
                "tags": {},
            }
        ],
    }


class TestPhase5AudioAttribution(unittest.TestCase):
    """Verify Phase 5 Audio Attribution Engine across all 6 formats and evidence rules."""

    def test_rejects_empty_and_unsupported_audio_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            empty_wav = tmp_dir / "empty.wav"
            empty_wav.write_bytes(b"")
            with self.assertRaises(AudioAttributionValidationError):
                analyze_audio_attribution(empty_wav, original_filename="empty.wav")

            bad_ext = tmp_dir / "track.wma"
            bad_ext.write_bytes(b"0123456789")
            with self.assertRaises(AudioAttributionValidationError):
                analyze_audio_attribution(bad_ext, original_filename="track.wma")

    def test_supports_all_six_audio_formats(self) -> None:
        samples = {
            ".mp3": _build_id3v2_mp3({}),
            ".wav": _build_wav_with_info({}),
            ".flac": _build_flac_with_vorbis("reference libFLAC", {}),
            ".m4a": struct.pack(">I", 20) + b"ftypM4A " + struct.pack(">I", 0) + b"M4A ",
            ".aac": b"\xff\xf1\x50\x80\x02\x1f\xfc" + (b"\x00" * 32),
            ".ogg": _build_ogg_with_vorbis("libvorbis", {}),
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for ext, payload in samples.items():
                path = tmp_dir / f"clip{ext}"
                path.write_bytes(payload)
                res = analyze_audio_attribution(
                    path,
                    original_filename=f"clip{ext}",
                    existing_analysis=_mock_audio_analysis(),
                    ffprobe_output=_mock_ffprobe_audio(codec=ext.lstrip(".")),
                )
                self.assertEqual(res["media_type"], "audio")
                self.assertEqual(res["metadata_investigation"]["container_format"], ext.lstrip(".").upper())
                self.assertFalse(res["media_classification"]["ml_model_available"])
                self.assertIsNotNone(res["media_classification"]["proposed_audio_model_module"])
                self.assertEqual(res["ai_generation_attribution"]["summary"], MSG_AI_NOT_DETECTED_NO_TOOL)

    def test_mp3_id3_identifies_elevenlabs_and_audacity(self) -> None:
        mp3_bytes = _build_id3v2_mp3(
            {
                "TENC": "Generated with ElevenLabs Voice Engine",
                "TSSE": "Audacity 3.6.1 / Lavf60",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice.mp3"
            path.write_bytes(mp3_bytes)
            res = analyze_audio_attribution(
                path,
                original_filename="voice.mp3",
                existing_analysis=_mock_audio_analysis(
                    speech_status="completed",
                    speech_pred="ai_speech",
                    speech_conf=0.91,
                ),
                ffprobe_output=_mock_ffprobe_audio(codec="mp3"),
            )
            self.assertEqual(res["media_classification"]["classification"], "AI-generated")
            self.assertTrue(res["metadata_investigation"]["id3_present"])
            self.assertEqual(res["ai_generation_attribution"]["tool"], "ElevenLabs")
            self.assertEqual(
                res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
            )
            self.assertEqual(res["editing_application_attribution"]["application"], "Audacity")
            self.assertEqual(
                res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_METADATA_MATCH
            )

    def test_flac_vorbis_and_wav_riff_metadata_and_c2pa(self) -> None:
        flac_bytes = _build_flac_with_vorbis(
            "Lavf", {"ENCODER": "FL Studio 21", "COMMENT": "Track generated via Udio AI"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            flac_path = Path(tmp) / "music.flac"
            flac_path.write_bytes(flac_bytes)
            res_flac = analyze_audio_attribution(
                flac_path,
                original_filename="music.flac",
                existing_analysis=_mock_audio_analysis(
                    audio_status="completed",
                    audio_pred="synthetic_audio",
                    audio_conf=0.87,
                ),
                ffprobe_output=_mock_ffprobe_audio(codec="flac"),
            )
            self.assertEqual(res_flac["ai_generation_attribution"]["tool"], "Udio")
            self.assertEqual(res_flac["editing_application_attribution"]["application"], "FL Studio")

            # Verified C2PA WAV test
            wav_bytes = _build_wav_with_info(
                {"ISFT": "Adobe Audition 24.0"},
                extra_chunks=[(b"C2PA", b"signed-c2pa-placeholder")],
            )
            wav_path = Path(tmp) / "signed.wav"
            wav_path.write_bytes(wav_bytes)

            def _valid_audio_c2pa(**_kwargs):
                return {
                    "active_manifest": "urn:uuid:audio-c2pa-1",
                    "validation_status": [],
                    "manifests": {
                        "urn:uuid:audio-c2pa-1": {
                            "claim_generator": "Suno AI",
                            "signature_info": {"issuer": "Suno"},
                            "assertions": [
                                {
                                    "label": "c2pa.actions",
                                    "data": {
                                        "actions": [
                                            {
                                                "action": "c2pa.created",
                                                "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                                                "softwareAgent": "Suno v4",
                                            },
                                            {
                                                "action": "c2pa.edited",
                                                "softwareAgent": "Adobe Audition 24.0",
                                            },
                                        ]
                                    },
                                }
                            ],
                        }
                    },
                }

            res_wav = analyze_audio_attribution(
                wav_path,
                original_filename="signed.wav",
                existing_analysis=_mock_audio_analysis(
                    audio_status="completed",
                    audio_pred="synthetic_audio",
                    audio_conf=0.95,
                ),
                ffprobe_output=_mock_ffprobe_audio(codec="wav"),
                c2pa_reader_factory=_valid_audio_c2pa,
            )
            self.assertEqual(res_wav["c2pa_verification"]["status"], "VERIFIED")
            self.assertEqual(res_wav["ai_generation_attribution"]["tool"], "Suno")
            self.assertEqual(res_wav["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)
            self.assertEqual(res_wav["editing_application_attribution"]["application"], "Adobe Audition")
            self.assertEqual(
                res_wav["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED
            )

    def test_synthetic_audio_without_metadata_never_guesses_tool_or_daw(self) -> None:
        plain_mp3 = _build_id3v2_mp3({"TIT2": "Voice Memo"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "elevenlabs-suno-audacity-edit.mp3"
            path.write_bytes(plain_mp3)
            res = analyze_audio_attribution(
                path,
                original_filename="elevenlabs-suno-audacity-edit.mp3",
                existing_analysis=_mock_audio_analysis(
                    speech_status="completed",
                    speech_pred="ai_speech",
                    speech_conf=0.90,
                    elevated_segments=2,
                    noise_level="elevated",
                ),
                ffprobe_output=_mock_ffprobe_audio(codec="mp3"),
            )
            self.assertEqual(res["media_classification"]["classification"], "AI-generated and manipulated")
            self.assertEqual(res["ai_generation_attribution"]["tool"], "Unknown")
            self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
            self.assertEqual(res["ai_generation_attribution"]["summary"], MSG_AI_TOOL_UNKNOWN)

            self.assertEqual(res["editing_application_attribution"]["application"], "Unknown")
            self.assertEqual(res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)
            self.assertEqual(res["editing_application_attribution"]["summary"], MSG_EDITOR_UNKNOWN)


if __name__ == "__main__":
    unittest.main()
