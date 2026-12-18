"""Audio Authenticity & Acoustic Forensics Package."""

from app.audio_analysis.audio_detector import (
    AudioSyntheticDetector,
    build_audio_cnn_model,
    build_audio_mel_mfcc_model,
)
from app.audio_analysis.audio_pipeline import analyze_audio_bytes, analyze_audio_file
from app.audio_analysis.metadata import AudioMetadata, AudioValidationError, validate_and_decode_audio
from app.audio_analysis.speech_detector import SpeechSyntheticDetector, build_speech_crnn_model

__all__ = [
    "AudioMetadata",
    "AudioSyntheticDetector",
    "AudioValidationError",
    "SpeechSyntheticDetector",
    "analyze_audio_bytes",
    "analyze_audio_file",
    "build_audio_cnn_model",
    "build_audio_mel_mfcc_model",
    "build_speech_crnn_model",
    "validate_and_decode_audio",
]
