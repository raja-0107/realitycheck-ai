"""Audio validation, container metadata extraction, and FFmpeg PCM decoding."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.utils.file_validation import sanitize_filename


class AudioValidationError(ValueError):
    """Raised when an uploaded audio file is unsupported, empty, too large, or corrupted."""


@dataclass(frozen=True)
class AudioMetadata:
    """Validated metadata extracted from an uploaded audio file."""

    filename: str
    audio_format: str
    duration_seconds: float
    sample_rate: int
    channels: int
    codec: Optional[str]
    bitrate_bps: Optional[int]
    file_size_bytes: int
    analysis_sample_rate: int
    total_samples: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "audio_format": self.audio_format,
            "duration_seconds": round(self.duration_seconds, 3),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "codec": self.codec,
            "bitrate_bps": self.bitrate_bps,
            "file_size_bytes": self.file_size_bytes,
            "analysis_sample_rate": self.analysis_sample_rate,
            "total_samples": self.total_samples,
        }


def _probe_audio_ffprobe(audio_path: Path) -> Dict[str, Any]:
    """Inspect audio stream metadata via ffprobe when installed."""
    if not shutil.which("ffprobe"):
        return {}
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name,sample_rate,channels,bit_rate,duration:format=format_name,duration,bit_rate",
                "-of",
                "json",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        return {}
    return {}


def _decode_audio_ffmpeg(audio_path: Path, target_sr: int) -> np.ndarray:
    """Decode audio file to normalized mono float32 PCM waveform via FFmpeg."""
    if not shutil.which("ffmpeg"):
        raise AudioValidationError("FFmpeg is not installed on the server to decode this audio format.")

    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("Audio decoding timed out.") from exc
    except Exception as exc:
        raise AudioValidationError(f"Audio decoding failed ({type(exc).__name__}).") from exc

    if proc.returncode != 0 or not proc.stdout:
        raise AudioValidationError("Unable to decode audio file (corrupted or unsupported audio stream).")

    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AudioValidationError("Decoded audio stream contains zero samples.")

    # Clean NaN/Inf if any corrupted packets occurred
    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(samples, -1.0, 1.0).astype(np.float32)


def _decode_wav_fallback(audio_path: Path, target_sr: int) -> Tuple[int, int, float, np.ndarray]:
    """Pure-Python fallback for uncompressed PCM WAV files if FFmpeg is unavailable."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception as exc:
        raise AudioValidationError("Corrupted or unreadable WAV file.") from exc

    if sr <= 0 or channels <= 0 or n_frames <= 0:
        raise AudioValidationError("WAV file contains invalid stream parameters or zero frames.")

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise AudioValidationError(f"Unsupported WAV sample width: {sampwidth * 8}-bit.")

    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)

    duration = n_frames / float(sr)
    if sr != target_sr and arr.size > 1:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(sr), int(target_sr))
        arr = resample_poly(arr, target_sr // g, sr // g).astype(np.float32)

    return sr, channels, duration, np.clip(arr, -1.0, 1.0).astype(np.float32)


def validate_and_decode_audio(
    audio_path: Path,
    original_filename: Optional[str] = None,
    target_sample_rate: Optional[int] = None,
) -> Tuple[AudioMetadata, np.ndarray]:
    """Validate audio file format, size, metadata, and decode normalized mono waveform."""
    if not audio_path.is_file():
        raise AudioValidationError("Audio file does not exist.")

    file_size = audio_path.stat().st_size
    if file_size <= 0:
        raise AudioValidationError("Uploaded audio file is empty.")

    if file_size > settings.max_audio_size_bytes:
        max_mb = settings.max_audio_size_bytes / (1024 * 1024)
        raise AudioValidationError(
            f"Audio file exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    safe_name = sanitize_filename(original_filename or audio_path.name, fallback="audio.wav")
    ext = Path(safe_name).suffix.lower() or audio_path.suffix.lower()
    if ext not in settings.allowed_audio_extensions:
        raise AudioValidationError(
            f"Unsupported audio format '{ext or 'none'}'. Allowed: {', '.join(settings.allowed_audio_extensions)}."
        )

    analysis_sr = int(target_sample_rate or settings.audio_analysis_sample_rate)
    probe = _probe_audio_ffprobe(audio_path)
    streams = probe.get("streams") or []
    fmt_info = probe.get("format") or {}

    if probe and not streams:
        raise AudioValidationError("File does not contain a valid audio stream.")

    stream0 = streams[0] if streams else {}

    if shutil.which("ffmpeg") and probe:
        samples = _decode_audio_ffmpeg(audio_path, analysis_sr)
        orig_sr = int(stream0.get("sample_rate") or analysis_sr)
        channels = int(stream0.get("channels") or 1)
        codec = stream0.get("codec_name")
        raw_bitrate = stream0.get("bit_rate") or fmt_info.get("bit_rate")
        bitrate_bps = int(raw_bitrate) if raw_bitrate and str(raw_bitrate).isdigit() else None
        raw_dur = stream0.get("duration") or fmt_info.get("duration")
        duration = float(raw_dur) if raw_dur else (samples.size / float(analysis_sr))
    elif ext == ".wav":
        orig_sr, channels, duration, samples = _decode_wav_fallback(audio_path, analysis_sr)
        codec = "pcm"
        bitrate_bps = None
    else:
        raise AudioValidationError("Unable to probe or decode audio file.")

    if duration <= 0.0:
        duration = samples.size / float(analysis_sr)

    if duration < 0.1 or samples.size < int(analysis_sr * 0.1):
        raise AudioValidationError("Audio duration is too short for analysis (minimum 0.1 seconds).")

    if duration > settings.audio_max_duration_seconds:
        raise AudioValidationError(
            f"Audio exceeds maximum allowed duration of {settings.audio_max_duration_seconds:.0f} seconds."
        )

    metadata = AudioMetadata(
        filename=safe_name,
        audio_format=ext.lstrip(".").upper(),
        duration_seconds=duration,
        sample_rate=orig_sr,
        channels=channels,
        codec=codec,
        bitrate_bps=bitrate_bps,
        file_size_bytes=file_size,
        analysis_sample_rate=analysis_sr,
        total_samples=int(samples.size),
    )
    return metadata, samples
