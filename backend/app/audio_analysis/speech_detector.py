"""Synthetic Speech Detection (Human vs AI-Generated Speech) using TensorFlow 2.x / Keras."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.audio_analysis.audio_detector import AudioSyntheticDetector
from app.core.config import settings

DEFAULT_SPEECH_LABELS: Dict[str, str] = {
    "0": "human_speech",
    "1": "ai_speech",
}


def build_speech_crnn_model(
    num_classes: int = 2,
    mel_shape: Tuple[int, int, int] = (128, 128, 1),
    mfcc_shape: Tuple[int, int, int] = (40, 128, 1),
    dropout_rate: float = 0.35,
) -> Any:
    """Construct a TensorFlow 2.x / Keras CRNN + MFCC model for human vs AI speech detection.

    Branch 1 applies Conv2D + Bidirectional GRU across temporal frames of the Log-Mel
    spectrogram to capture prosody and neural vocoder temporal artifacts.
    Branch 2 extracts vocal-tract cepstral patterns from MFCCs via 2D convolutions.
    """
    import tensorflow as tf

    # Branch 1: CRNN (Conv2D -> temporal pooling -> Bidirectional GRU) over Log-Mel Spectrogram
    mel_in = tf.keras.Input(shape=mel_shape, name="mel_input")
    m = tf.keras.layers.Conv2D(24, (3, 3), padding="same", activation="relu", name="sp_mel_conv1")(mel_in)
    m = tf.keras.layers.BatchNormalization(name="sp_mel_bn1")(m)
    m = tf.keras.layers.MaxPooling2D((2, 2), name="sp_mel_pool1")(m)  # (64, 64, 24)

    m = tf.keras.layers.Conv2D(48, (3, 3), padding="same", activation="relu", name="sp_mel_conv2")(m)
    m = tf.keras.layers.BatchNormalization(name="sp_mel_bn2")(m)
    m = tf.keras.layers.MaxPooling2D((4, 2), name="sp_mel_pool2")(m)  # (16, 32, 48)

    # Collapse frequency axis via mean pooling while preserving 32 temporal frames: (batch, 32, 48)
    m_seq = tf.keras.layers.Permute((2, 1, 3), name="sp_time_major")(m)  # (batch, 32, 16, 48)
    m_seq = tf.keras.layers.Reshape((32, 16 * 48), name="sp_seq_reshape")(m_seq)
    m_seq = tf.keras.layers.Dense(64, activation="relu", name="sp_seq_proj")(m_seq)
    m_rnn = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(48, return_sequences=False, dropout=0.2),
        name="sp_bigru",
    )(m_seq)

    # Branch 2: Cepstral CNN over MFCC map (40, 128, 1)
    mfcc_in = tf.keras.Input(shape=mfcc_shape, name="mfcc_input")
    c = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="sp_mfcc_conv1")(mfcc_in)
    c = tf.keras.layers.BatchNormalization(name="sp_mfcc_bn1")(c)
    c = tf.keras.layers.MaxPooling2D((2, 2), name="sp_mfcc_pool1")(c)
    c = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="sp_mfcc_conv2")(c)
    c = tf.keras.layers.BatchNormalization(name="sp_mfcc_bn2")(c)
    c = tf.keras.layers.GlobalAveragePooling2D(name="sp_mfcc_gap")(c)

    merged = tf.keras.layers.Concatenate(name="speech_fusion_concat")([m_rnn, c])
    x = tf.keras.layers.Dense(64, activation="relu", name="speech_fusion_dense")(merged)
    x = tf.keras.layers.Dropout(dropout_rate, name="speech_top_dropout")(x)

    if num_classes <= 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="prediction")(x)

    return tf.keras.Model(
        inputs=[mel_in, mfcc_in],
        outputs=outputs,
        name="speech_synthetic_crnn_detector",
    )


class SpeechSyntheticDetector(AudioSyntheticDetector):
    """Loads a trained Keras human-vs-AI speech classifier from trained_models/speech_detector/."""

    MODEL_DISPLAY_NAME = "Synthetic Speech Detector (Mel-CRNN + MFCC)"

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        super().__init__(model_dir=model_dir or settings.speech_detector_dir)
        self.class_labels = {int(k): v for k, v in DEFAULT_SPEECH_LABELS.items()}

    def _find_checkpoint(self) -> Optional[Path]:
        if not self.model_dir.exists() or not self.model_dir.is_dir():
            return None

        preferred = (
            "speech_detector.keras",
            "speech_synthetic_detector.keras",
            "model.keras",
            "speech_detector.h5",
            "model.h5",
        )
        for name in preferred:
            candidate = self.model_dir / name
            if candidate.is_file():
                return candidate

        for pattern in ("*.keras", "*.h5"):
            matches = sorted(self.model_dir.glob(pattern))
            if matches:
                return matches[0]

        if (self.model_dir / "saved_model.pb").is_file():
            return self.model_dir

        return None
