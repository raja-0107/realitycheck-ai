"""Tests for Enhancement Phase 1: Complete Audio Analysis Pipeline."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from app.audio_analysis import (
    AudioSyntheticDetector,
    AudioValidationError,
    analyze_audio_bytes,
    analyze_audio_file,
    build_audio_cnn_model,
    validate_and_decode_audio,
)
from app.services.model_registry import ModelRegistry


def _write_synthetic_wav(path: Path, duration_sec: float = 4.2, sample_rate: int = 16000) -> None:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sample_rate), endpoint=False)
    # Multi-tone voice-like harmonic signal + quiet noise + brief quiet section
    signal = (
        0.35 * np.sin(2 * np.pi * 220.0 * t)
        + 0.15 * np.sin(2 * np.pi * 440.0 * t)
        + 0.08 * np.sin(2 * np.pi * 880.0 * t)
    )
    rng = np.random.default_rng(42)
    signal = signal + rng.normal(0.0, 0.01, size=signal.shape)
    # Inject brief low-energy segment in the middle
    mid_start = int(2.0 * sample_rate)
    mid_end = int(2.5 * sample_rate)
    signal[mid_start:mid_end] *= 0.02
    pcm16 = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _transcode_via_ffmpeg(src_wav: Path, dest_path: Path) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src_wav), str(dest_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"FFmpeg failed for {dest_path.name}: {proc.stderr}"


@pytest.mark.parametrize("ext", [".wav", ".mp3", ".m4a", ".flac", ".ogg"])
def test_supported_audio_formats_metadata_and_decode(tmp_path: Path, ext: str) -> None:
    wav_path = tmp_path / "source.wav"
    _write_synthetic_wav(wav_path, duration_sec=3.0, sample_rate=16000)

    target_path = wav_path if ext == ".wav" else (tmp_path / f"sample{ext}")
    if ext != ".wav":
        _transcode_via_ffmpeg(wav_path, target_path)

    meta, samples = validate_and_decode_audio(target_path, original_filename=f"clip{ext}")
    assert meta.audio_format == ext.lstrip(".").upper()
    assert meta.duration_seconds == pytest.approx(3.0, abs=0.25)
    assert meta.sample_rate > 0
    assert meta.channels >= 1
    assert samples.ndim == 1
    assert samples.size > 16000


def test_audio_validation_rejects_invalid_and_empty_inputs(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.wav"
    empty_file.write_bytes(b"")
    with pytest.raises(AudioValidationError):
        validate_and_decode_audio(empty_file)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioValidationError):
        validate_and_decode_audio(bad_ext)

    corrupt_mp3 = tmp_path / "corrupt.mp3"
    corrupt_mp3.write_bytes(b"THIS_IS_NOT_VALID_AUDIO_STREAM_BYTES" * 10)
    with pytest.raises(AudioValidationError):
        validate_and_decode_audio(corrupt_mp3)


def test_audio_pipeline_visualizations_features_segments_and_missing_weights(
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "interview.wav"
    _write_synthetic_wav(wav_path, duration_sec=4.5, sample_rate=16000)

    artifact_dir = tmp_path / "artifacts"
    registry = ModelRegistry(
        efficientnet_dir=tmp_path / "m1",
        manipulation_dir=tmp_path / "m2",
        unet_dir=tmp_path / "m3",
        audio_dir=tmp_path / "audio_m",
    )
    registry.load_all()

    result = analyze_audio_file(
        audio_path=wav_path,
        original_filename="interview.wav",
        registry=registry,
        artifact_dir=artifact_dir,
        analysis_id="aud_test_01",
        segment_seconds=1.5,
    )

    assert result["analysis_id"] == "aud_test_01"
    assert result["media_type"] == "audio"
    assert result["status"] == "completed"
    assert result["audio_metadata"]["sample_rate"] == 16000
    assert result["audio_metadata"]["channels"] == 1
    assert len(result["waveform_points"]) > 10

    spectral = result["spectral_features"]
    assert spectral["n_mfcc"] == 13
    assert len(spectral["mfcc_summary"]) == 13
    assert spectral["spectral_centroid_hz"]["mean"] > 0
    assert 0.0 <= spectral["spectral_flatness"]["mean"] <= 1.0

    noise = result["noise_analysis"]
    assert noise["status"] == "completed"
    assert "snr_estimate_db" in noise
    assert "noise_floor_dbfs" in noise

    segments = result["segments"]
    assert len(segments) >= 2
    assert segments[0]["start_seconds"] == 0.0
    assert segments[0]["start_formatted"] == "00:00:00.000"
    assert segments[-1]["end_seconds"] >= 4.0

    # Honest unavailable state when no audio weights are present
    synth = result["synthetic_audio_detection"]
    assert synth["status"] == "unavailable"
    assert synth["predicted_class"] is None
    assert synth["confidence"] is None

    speech = result["synthetic_speech_detection"]
    assert speech["status"] == "unavailable"
    assert speech["predicted_class"] is None
    assert speech["confidence"] is None

    # All 4 visualization PNGs created and non-empty
    vis = result["visualizations"]
    for key in ("waveform_path", "spectrogram_path", "mel_spectrogram_path", "mfcc_path"):
        assert vis[key] is not None
        png_file = artifact_dir / vis[key]
        assert png_file.is_file()
        assert png_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Must be cleanly JSON-serializable
    serialized = json.dumps(result)
    assert '"media_type": "audio"' in serialized


def test_audio_synthetic_keras_model_load_and_inference(tmp_path: Path) -> None:
    model_dir = tmp_path / "audio_model"
    model_dir.mkdir(parents=True)

    model = build_audio_cnn_model(num_classes=2, input_shape=(128, 128, 1))
    ckpt = model_dir / "audio_detector.keras"
    model.save(str(ckpt))
    (model_dir / "class_labels.json").write_text(
        json.dumps({"0": "real_audio", "1": "synthetic_audio"}), encoding="utf-8"
    )

    detector = AudioSyntheticDetector(model_dir=model_dir)
    assert detector.load() is True
    assert detector.is_loaded is True

    wav_path = tmp_path / "voice.wav"
    _write_synthetic_wav(wav_path, duration_sec=2.5, sample_rate=16000)

    registry = ModelRegistry(
        efficientnet_dir=tmp_path / "m1",
        manipulation_dir=tmp_path / "m2",
        unet_dir=tmp_path / "m3",
        audio_dir=model_dir,
    )
    registry.load_all()

    result = analyze_audio_bytes(
        audio_bytes=wav_path.read_bytes(),
        filename="voice.wav",
        registry=registry,
        artifact_dir=tmp_path / "arts",
    )

    synth = result["synthetic_audio_detection"]
    assert synth["status"] == "completed"
    assert synth["predicted_class"] in ("real_audio", "synthetic_audio")
    assert 0.0 <= synth["confidence"] <= 1.0
    assert set(synth["class_probabilities"].keys()) == {"real_audio", "synthetic_audio"}


def test_colab_audio_mel_mfcc_export_and_compatibility_check(tmp_path: Path) -> None:
    import tensorflow as tf
    from app.audio_analysis import build_audio_mel_mfcc_model

    model_dir = tmp_path / "audio_mel_mfcc"
    model_dir.mkdir(parents=True)

    model = build_audio_mel_mfcc_model(
        num_classes=2, mel_shape=(128, 128, 1), mfcc_shape=(40, 128, 1)
    )
    model.save(str(model_dir / "audio_detector.keras"))
    (model_dir / "class_labels.json").write_text(
        json.dumps({"0": "real_audio", "1": "synthetic_audio"}), encoding="utf-8"
    )
    (model_dir / "preprocessing_config.json").write_text(
        json.dumps(
            {
                "feature_mode": "librosa_mel_mfcc",
                "mel_shape": [128, 128, 1],
                "mfcc_shape": [40, 128, 1],
                "n_fft": 1024,
                "hop_length": 256,
                "duration_seconds": 4.0,
                "positive_label_index": 1,
            }
        ),
        encoding="utf-8",
    )

    detector = AudioSyntheticDetector(model_dir=model_dir)
    assert detector.load() is True
    assert detector.feature_mode == "librosa_mel_mfcc"

    # Test with 6.0s clip to verify multi-window averaging
    samples = np.random.default_rng(7).normal(0.0, 0.1, size=16000 * 6).astype(np.float32)
    out = detector.predict(samples, sample_rate=16000)
    assert out["status"] == "completed"
    assert out["predicted_class"] in ("real_audio", "synthetic_audio")
    assert 0.0 <= out["confidence"] <= 1.0

    bad_dir = tmp_path / "bad_audio"
    bad_dir.mkdir()
    bad_model = tf.keras.Sequential([tf.keras.Input(shape=(16,)), tf.keras.layers.Dense(1)])
    bad_model.save(str(bad_dir / "audio_detector.keras"))
    bad_det = AudioSyntheticDetector(model_dir=bad_dir)
    assert bad_det.load() is False
    assert bad_det.status == "load_failed"


def test_colab_speech_crnn_export_and_compatibility_check(tmp_path: Path) -> None:
    import tensorflow as tf
    from app.audio_analysis import SpeechSyntheticDetector, build_speech_crnn_model

    # Missing weights directory handled gracefully
    empty_dir = tmp_path / "empty_speech"
    empty_dir.mkdir(parents=True)
    missing_det = SpeechSyntheticDetector(model_dir=empty_dir)
    assert missing_det.load() is False
    assert missing_det.status == "weights_missing"

    model_dir = tmp_path / "speech_detector"
    model_dir.mkdir(parents=True)

    model = build_speech_crnn_model(
        num_classes=2, mel_shape=(128, 128, 1), mfcc_shape=(40, 128, 1)
    )
    model.save(str(model_dir / "speech_detector.keras"))
    (model_dir / "class_labels.json").write_text(
        json.dumps({"0": "human_speech", "1": "ai_speech"}), encoding="utf-8"
    )
    (model_dir / "preprocessing_config.json").write_text(
        json.dumps(
            {
                "feature_mode": "librosa_mel_mfcc",
                "mel_shape": [128, 128, 1],
                "mfcc_shape": [40, 128, 1],
                "n_fft": 1024,
                "hop_length": 256,
                "duration_seconds": 4.0,
                "positive_label_index": 1,
            }
        ),
        encoding="utf-8",
    )

    detector = SpeechSyntheticDetector(model_dir=model_dir)
    assert detector.load() is True
    assert detector.feature_mode == "librosa_mel_mfcc"

    wav_path = tmp_path / "speech_sample.wav"
    _write_synthetic_wav(wav_path, duration_sec=4.5, sample_rate=16000)

    registry = ModelRegistry(
        efficientnet_dir=tmp_path / "m1",
        manipulation_dir=tmp_path / "m2",
        unet_dir=tmp_path / "m3",
        speech_dir=model_dir,
    )
    registry.load_all()

    result = analyze_audio_bytes(
        audio_bytes=wav_path.read_bytes(),
        filename="speech_sample.wav",
        registry=registry,
        artifact_dir=tmp_path / "speech_arts",
    )
    speech_out = result["synthetic_speech_detection"]
    assert speech_out["status"] == "completed"
    assert speech_out["predicted_class"] in ("human_speech", "ai_speech")
    assert 0.0 <= speech_out["confidence"] <= 1.0
    assert set(speech_out["class_probabilities"].keys()) == {"human_speech", "ai_speech"}

    bad_dir = tmp_path / "bad_speech"
    bad_dir.mkdir()
    bad_model = tf.keras.Sequential([tf.keras.Input(shape=(16,)), tf.keras.layers.Dense(1)])
    bad_model.save(str(bad_dir / "speech_detector.keras"))
    bad_det = SpeechSyntheticDetector(model_dir=bad_dir)
    assert bad_det.load() is False
    assert bad_det.status == "load_failed"


