"""Synthetic / AI-Generated Audio Detection using TensorFlow 2.x / Keras."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np

from app.audio_analysis.features import compute_mel_and_mfcc_tensors, compute_mel_model_tensor
from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_AUDIO_LABELS: Dict[str, str] = {
    "0": "real_audio",
    "1": "synthetic_audio",
}

AUDIO_DETECTOR_LIMITATIONS: Tuple[str, ...] = (
    "Synthetic audio detection relies on acoustic patterns learned from its training corpus and may generalize imperfectly to unseen voice-cloning models.",
    "Heavy background noise, low-bitrate codecs, or telephone bandwidth compression can reduce confidence.",
    "Model predictions are automated investigative indicators and not definitive forensic proof.",
)


def build_audio_cnn_model(
    num_classes: int = 2,
    input_shape: Tuple[int, int, int] = (128, 128, 1),
    dropout_rate: float = 0.3,
) -> Any:
    """Construct a compact TensorFlow 2.x / Keras CNN classifier for normalized Mel spectrograms."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="mel_input")
    x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="conv_1")(inputs)
    x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool_1")(x)

    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv_2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool_2")(x)

    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="top_conv")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="top_dropout")(x)

    if num_classes <= 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="prediction")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="audio_synthetic_cnn")


def build_audio_mel_mfcc_model(
    num_classes: int = 2,
    mel_shape: Tuple[int, int, int] = (128, 128, 1),
    mfcc_shape: Tuple[int, int, int] = (40, 128, 1),
    dropout_rate: float = 0.35,
) -> Any:
    """Construct dual-branch TensorFlow 2.x / Keras CNN over Mel spectrogram + MFCC inputs."""
    import tensorflow as tf

    mel_in = tf.keras.Input(shape=mel_shape, name="mel_input")
    m = tf.keras.layers.Conv2D(24, (3, 3), padding="same", activation="relu", name="mel_conv1")(mel_in)
    m = tf.keras.layers.BatchNormalization(name="mel_bn1")(m)
    m = tf.keras.layers.MaxPooling2D((2, 2), name="mel_pool1")(m)
    m = tf.keras.layers.Conv2D(48, (3, 3), padding="same", activation="relu", name="mel_conv2")(m)
    m = tf.keras.layers.BatchNormalization(name="mel_bn2")(m)
    m = tf.keras.layers.MaxPooling2D((2, 2), name="mel_pool2")(m)
    m = tf.keras.layers.Conv2D(96, (3, 3), padding="same", activation="relu", name="mel_top_conv")(m)
    m = tf.keras.layers.GlobalAveragePooling2D(name="mel_gap")(m)

    mfcc_in = tf.keras.Input(shape=mfcc_shape, name="mfcc_input")
    c = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="mfcc_conv1")(mfcc_in)
    c = tf.keras.layers.BatchNormalization(name="mfcc_bn1")(c)
    c = tf.keras.layers.MaxPooling2D((2, 2), name="mfcc_pool1")(c)
    c = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="mfcc_conv2")(c)
    c = tf.keras.layers.BatchNormalization(name="mfcc_bn2")(c)
    c = tf.keras.layers.GlobalAveragePooling2D(name="mfcc_gap")(c)

    merged = tf.keras.layers.Concatenate(name="mel_mfcc_concat")([m, c])
    x = tf.keras.layers.Dense(64, activation="relu", name="fusion_dense")(merged)
    x = tf.keras.layers.Dropout(dropout_rate, name="top_dropout")(x)

    if num_classes <= 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="prediction")(x)

    return tf.keras.Model(inputs=[mel_in, mfcc_in], outputs=outputs, name="audio_mel_mfcc_detector")


class AudioSyntheticDetector:
    """Loads a trained Keras audio authenticity model when present and executes inference."""

    MODEL_DISPLAY_NAME = "Synthetic Audio Detector (Mel + MFCC CNN)"

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir: Path = (model_dir or settings.audio_detector_dir).resolve()
        self.model: Any = None
        self.model_path: Optional[Path] = None
        self.is_loaded: bool = False
        self.status: str = "uninitialized"
        self.status_reason: Optional[str] = None
        self.class_labels: Dict[int, str] = {int(k): v for k, v in DEFAULT_AUDIO_LABELS.items()}
        self.input_shape: Tuple[int, int, int] = (128, 128, 1)
        self.mfcc_shape: Tuple[int, int, int] = (40, 128, 1)
        self.feature_mode: str = "mel_only"
        self.n_fft: int = 1024
        self.hop_length: int = 256
        self.duration_seconds: float = 4.0
        self.positive_label_index: int = 1
        self.last_conv_layer_name: Optional[str] = None

    def _find_checkpoint(self) -> Optional[Path]:
        if not self.model_dir.exists() or not self.model_dir.is_dir():
            return None

        preferred = (
            "audio_detector.keras",
            "audio_synthetic_detector.keras",
            "model.keras",
            "audio_detector.h5",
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

    def _load_metadata(self) -> None:
        labels_file = self.model_dir / "class_labels.json"
        if labels_file.is_file():
            raw_labels = json.loads(labels_file.read_text(encoding="utf-8"))
            self.class_labels = {int(k): str(v) for k, v in raw_labels.items()}

        meta_file = None
        for candidate_name in ("preprocessing_config.json", "model_meta.json"):
            candidate = self.model_dir / candidate_name
            if candidate.is_file():
                meta_file = candidate
                break

        if meta_file is not None:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            mel_s = meta.get("mel_shape") or meta.get("input_shape")
            if isinstance(mel_s, (list, tuple)) and len(mel_s) == 3:
                self.input_shape = (int(mel_s[0]), int(mel_s[1]), int(mel_s[2]))
            mfcc_s = meta.get("mfcc_shape")
            if isinstance(mfcc_s, (list, tuple)) and len(mfcc_s) == 3:
                self.mfcc_shape = (int(mfcc_s[0]), int(mfcc_s[1]), int(mfcc_s[2]))
            if meta.get("feature_mode"):
                self.feature_mode = str(meta["feature_mode"])
            if meta.get("n_fft"):
                self.n_fft = int(meta["n_fft"])
            if meta.get("hop_length"):
                self.hop_length = int(meta["hop_length"])
            if meta.get("duration_seconds"):
                self.duration_seconds = float(meta["duration_seconds"])
            if "positive_label_index" in meta:
                self.positive_label_index = int(meta["positive_label_index"])
            if "last_conv_layer_name" in meta and meta["last_conv_layer_name"]:
                self.last_conv_layer_name = str(meta["last_conv_layer_name"])

    def load(self) -> bool:
        """Load trained Keras audio detector checkpoint if available; never fabricate weights."""
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            self.is_loaded = False
            self.model = None
            self.model_path = None
            self.status = "weights_missing"
            self.status_reason = (
                f"No trained audio detector checkpoint found in {self.model_dir.name}/. "
                "DSP spectral, MFCC, segmentation, and noise analyses still completed."
            )
            logger.info(self.status_reason)
            return False

        try:
            import tensorflow as tf
        except ImportError:
            self.is_loaded = False
            self.model = None
            self.status = "dependency_missing"
            self.status_reason = "TensorFlow 2.x is not installed in the current Python environment."
            return False

        try:
            self._load_metadata()
            loaded_model = tf.keras.models.load_model(str(checkpoint), compile=False)

            model_inputs = getattr(loaded_model, "inputs", None) or []
            if len(model_inputs) == 2:
                mel_s = tuple(loaded_model.inputs[0].shape)
                mfcc_s = tuple(loaded_model.inputs[1].shape)
                if len(mel_s) != 4 or len(mfcc_s) != 4:
                    raise ValueError(f"Expected 4D dual inputs (mel, mfcc), found {mel_s}, {mfcc_s}")
                self.feature_mode = "librosa_mel_mfcc"
                if mel_s[1] and mel_s[2]:
                    self.input_shape = (int(mel_s[1]), int(mel_s[2]), int(mel_s[3] or 1))
                if mfcc_s[1] and mfcc_s[2]:
                    self.mfcc_shape = (int(mfcc_s[1]), int(mfcc_s[2]), int(mfcc_s[3] or 1))
            elif len(model_inputs) == 1:
                m_shape = tuple(loaded_model.inputs[0].shape)
                if len(m_shape) != 4:
                    raise ValueError(f"Expected 4D spectrogram input shape, found {m_shape}")
                if m_shape[3] not in (None, 1, 3):
                    raise ValueError(f"Expected 1 or 3 input channels, found {m_shape[3]}")
                self.feature_mode = "mel_only"
                if m_shape[1] and m_shape[2]:
                    self.input_shape = (int(m_shape[1]), int(m_shape[2]), int(m_shape[3] or 1))
            else:
                raise ValueError(f"Unsupported model input count: {len(model_inputs)}")

            self.model = loaded_model
            self.model_path = checkpoint
            self.is_loaded = True
            self.status = "loaded"
            self.status_reason = None
            logger.info("Loaded audio synthetic detector checkpoint: %s", checkpoint.name)
            return True
        except Exception as exc:
            self.is_loaded = False
            self.model = None
            self.model_path = checkpoint
            self.status = "load_failed"
            self.status_reason = f"Failed to load audio detector checkpoint ({type(exc).__name__}: {exc})."
            logger.exception("Failed loading audio detector from %s", checkpoint)
            return False

    def predict(self, samples: "np.ndarray", sample_rate: int) -> Dict[str, Any]:
        """Run synthetic/AI-generated audio classification if model weights are loaded."""
        if not self.is_loaded or self.model is None:
            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": None,
                "confidence": None,
                "class_probabilities": None,
                "status": "unavailable",
                "reason": self.status_reason or "Audio synthetic detection model is not loaded.",
                "limitations": list(AUDIO_DETECTOR_LIMITATIONS),
            }

        try:
            import numpy as np

            if self.feature_mode == "librosa_mel_mfcc":
                mel_batch, mfcc_batch = compute_mel_and_mfcc_tensors(
                    samples,
                    sample_rate=sample_rate,
                    mel_shape=(self.input_shape[0], self.input_shape[1]),
                    mfcc_shape=(self.mfcc_shape[0], self.mfcc_shape[1]),
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    duration_seconds=self.duration_seconds,
                )
                if self.input_shape[2] == 3:
                    mel_batch = np.repeat(mel_batch, 3, axis=-1)
                if self.mfcc_shape[2] == 3:
                    mfcc_batch = np.repeat(mfcc_batch, 3, axis=-1)
                raw_output = self.model([mel_batch, mfcc_batch], training=False)
                # Average window predictions across clip
                probs_arr = np.mean(np.asarray(raw_output, dtype=np.float32), axis=0).squeeze()
            else:
                tensor = compute_mel_model_tensor(
                    samples,
                    sample_rate=sample_rate,
                    target_shape=(self.input_shape[0], self.input_shape[1]),
                )
                if self.input_shape[2] == 3:
                    tensor = np.repeat(tensor, 3, axis=-1)
                raw_output = self.model(tensor, training=False)
                probs_arr = np.asarray(raw_output, dtype=np.float32).squeeze()

            class_probabilities: Dict[str, float] = {}
            if probs_arr.ndim == 0 or probs_arr.size == 1:
                pos_prob = float(np.clip(probs_arr.item(), 0.0, 1.0))
                neg_prob = float(1.0 - pos_prob)
                neg_idx = 0 if self.positive_label_index == 1 else 1
                neg_label = self.class_labels.get(neg_idx, f"class_{neg_idx}")
                pos_label = self.class_labels.get(
                    self.positive_label_index, f"class_{self.positive_label_index}"
                )
                class_probabilities[neg_label] = round(neg_prob, 6)
                class_probabilities[pos_label] = round(pos_prob, 6)
                if pos_prob >= 0.5:
                    predicted_class = pos_label
                    confidence = pos_prob
                else:
                    predicted_class = neg_label
                    confidence = neg_prob
            else:
                flat = probs_arr.reshape(-1)
                total = float(np.sum(flat))
                if total > 0 and not np.isclose(total, 1.0, atol=1e-2):
                    exp_vals = np.exp(flat - np.max(flat))
                    flat = exp_vals / np.sum(exp_vals)
                for idx, val in enumerate(flat):
                    label = self.class_labels.get(idx, f"class_{idx}")
                    class_probabilities[label] = round(float(val), 6)
                best_idx = int(np.argmax(flat))
                predicted_class = self.class_labels.get(best_idx, f"class_{best_idx}")
                confidence = float(flat[best_idx])

            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": predicted_class,
                "confidence": round(confidence, 6),
                "class_probabilities": class_probabilities,
                "status": "completed",
                "reason": None,
                "limitations": list(AUDIO_DETECTOR_LIMITATIONS),
            }
        except Exception as exc:
            logger.exception("Audio synthetic detector inference failure")
            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": None,
                "confidence": None,
                "class_probabilities": None,
                "status": "failed",
                "reason": f"Audio model inference error ({type(exc).__name__}).",
                "limitations": list(AUDIO_DETECTOR_LIMITATIONS),
            }

    def health_info(self) -> Dict[str, Any]:
        return {
            "name": self.MODEL_DISPLAY_NAME,
            "loaded": self.is_loaded,
            "status": self.status,
            "reason": self.status_reason,
            "optional": True,
            "input_size": list(self.input_shape),
            "classes": [self.class_labels[k] for k in sorted(self.class_labels)],
        }
