"""Phase 1: AI-Generated Image Detection using TensorFlow 2.x / Keras EfficientNet-B0."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np

from app.core.config import settings
from app.image_analysis.preprocessing import PreprocessingConfig, preprocess_image_array

logger = logging.getLogger(__name__)

DEFAULT_CLASS_LABELS: Dict[str, str] = {
    "0": "real",
    "1": "ai_generated",
}

EFFICIENTNET_LIMITATIONS: Tuple[str, ...] = (
    "EfficientNet-B0 evaluates visual patterns learned from its training distribution and cannot detect every AI image generator.",
    "Post-processing such as heavy compression, cropping, or resizing may affect prediction confidence.",
    "Model predictions are automated investigative indicators, not definitive proof of authenticity.",
)


def build_efficientnet_b0_model(
    num_classes: int = 2,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.3,
    weights: Optional[str] = "imagenet",
    trainable_backbone: bool = False,
) -> Any:
    """Construct the TensorFlow 2.x / Keras EfficientNet-B0 classifier architecture.

    Args:
        num_classes: Number of output classes (2 produces binary sigmoid or 2-unit softmax;
            when num_classes == 2 we use 1 sigmoid unit by default for binary classification).
        input_shape: Input image shape (H, W, C), expecting float32 pixels in [0, 255].
        dropout_rate: Dropout rate before final dense layer.
        weights: 'imagenet' for transfer learning or None for uninitialized graph creation.
        trainable_backbone: Whether the EfficientNetB0 backbone layers are trainable.

    Returns:
        Uncompiled tf.keras.Model instance.
    """
    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling=None,
    )
    backbone.trainable = trainable_backbone

    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(backbone.output)
    x = tf.keras.layers.Dropout(dropout_rate, name="top_dropout")(x)

    if num_classes <= 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    else:
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="prediction")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="efficientnet_b0_ai_detector")


class EfficientNetAIDetector:
    """Loads an existing trained EfficientNet-B0 Keras model and executes inference."""

    MODEL_DISPLAY_NAME = "EfficientNet-B0"

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir: Path = (model_dir or settings.efficientnet_dir).resolve()
        self.model: Any = None
        self.model_path: Optional[Path] = None
        self.is_loaded: bool = False
        self.status: str = "uninitialized"
        self.status_reason: Optional[str] = None
        self.class_labels: Dict[int, str] = {int(k): v for k, v in DEFAULT_CLASS_LABELS.items()}
        self.preprocessing_config: PreprocessingConfig = PreprocessingConfig(
            target_size=(224, 224),
            color_mode="RGB",
            normalization="efficientnet_built_in",
        )
        self.positive_label_index: int = 1
        self.last_conv_layer_name: Optional[str] = None

    def _find_checkpoint(self) -> Optional[Path]:
        """Locate the first supported Keras model file inside model_dir."""
        if not self.model_dir.exists() or not self.model_dir.is_dir():
            return None

        preferred = (
            "image_detector.keras",
            "efficientnet_ai_detector.keras",
            "efficientnet_b0.keras",
            "model.keras",
            "image_detector.h5",
            "efficientnet_ai_detector.h5",
            "efficientnet_b0.h5",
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

        saved_model_pb = self.model_dir / "saved_model.pb"
        if saved_model_pb.is_file():
            return self.model_dir

        return None

    def _load_metadata(self) -> None:
        """Load class_labels.json and preprocessing_config.json / model_meta.json if present."""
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
            raw_size = meta.get("input_size") or meta.get("image_size") or [224, 224]
            if isinstance(raw_size, int):
                input_size = [raw_size, raw_size]
            else:
                input_size = list(raw_size)
            self.preprocessing_config = PreprocessingConfig(
                target_size=(int(input_size[0]), int(input_size[1])),
                color_mode=meta.get("color_mode", "RGB"),
                normalization=meta.get("normalization", "efficientnet_built_in"),
            )
            if "positive_label_index" in meta:
                self.positive_label_index = int(meta["positive_label_index"])
            if "last_conv_layer_name" in meta and meta["last_conv_layer_name"]:
                self.last_conv_layer_name = str(meta["last_conv_layer_name"])

    def _detect_last_conv_layer(self) -> Optional[str]:
        """Inspect loaded Keras model graph to identify the last convolutional layer for Grad-CAM."""
        if self.model is None:
            return None
        try:
            import tensorflow as tf

            for layer in reversed(self.model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    return layer.name
                if hasattr(layer, "layers"):
                    for sublayer in reversed(layer.layers):
                        if isinstance(sublayer, tf.keras.layers.Conv2D):
                            return f"{layer.name}/{sublayer.name}"
        except Exception as exc:  # pragma: no cover - defensive graph inspection
            logger.warning("Could not inspect Conv2D layer for Grad-CAM: %s", exc)
        return None

    def load(self) -> bool:
        """Load trained EfficientNet-B0 / image_detector checkpoint once. Never invents or trains weights."""
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            self.is_loaded = False
            self.model = None
            self.model_path = None
            self.status = "weights_missing"
            self.status_reason = (
                f"No trained EfficientNet-B0 checkpoint found in {self.model_dir.name}/. "
                "Place a trained .keras/.h5 model or run backend/scripts/train_efficientnet.py."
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
            logger.warning(self.status_reason)
            return False

        try:
            self._load_metadata()
            loaded_model = tf.keras.models.load_model(str(checkpoint), compile=False)

            # Verify 4D image input compatibility (batch, height, width, channels)
            m_shape = getattr(loaded_model, "input_shape", None)
            if not isinstance(m_shape, (list, tuple)) or len(m_shape) != 4:
                raise ValueError(f"Expected 4D image input shape, found {m_shape}")
            in_h, in_w, in_c = m_shape[1], m_shape[2], m_shape[3]
            if in_c not in (None, 3):
                raise ValueError(f"Expected 3-channel RGB/BGR input, found {in_c} channels")
            if in_h and in_w and (int(in_w), int(in_h)) != self.preprocessing_config.target_size:
                self.preprocessing_config = PreprocessingConfig(
                    target_size=(int(in_w), int(in_h)),
                    color_mode=self.preprocessing_config.color_mode,
                    normalization=self.preprocessing_config.normalization,
                )

            self.model = loaded_model
            self.model_path = checkpoint
            self.is_loaded = True
            self.status = "loaded"
            self.status_reason = None
            if not self.last_conv_layer_name:
                self.last_conv_layer_name = self._detect_last_conv_layer()
            logger.info("Loaded EfficientNet-B0 checkpoint: %s", checkpoint.name)
            return True
        except Exception as exc:
            self.is_loaded = False
            self.model = None
            self.model_path = checkpoint
            self.status = "load_failed"
            self.status_reason = f"Failed to load EfficientNet-B0 checkpoint ({type(exc).__name__}: {exc})."
            logger.exception("Failed loading EfficientNet-B0 model from %s", checkpoint)
            return False

    def predict(self, rgb_image: "np.ndarray") -> Dict[str, Any]:
        """Run AI-generated image classification on an RGB uint8 numpy array."""
        if not self.is_loaded or self.model is None:
            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": None,
                "confidence": None,
                "class_probabilities": None,
                "status": "unavailable",
                "reason": self.status_reason or "EfficientNet-B0 model is not loaded.",
                "limitations": list(EFFICIENTNET_LIMITATIONS),
            }

        try:
            import numpy as np

            batch = preprocess_image_array(rgb_image, self.preprocessing_config)
            raw_output = self.model(batch, training=False)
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
                    # Apply softmax only if raw logits were exported instead of probabilities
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
                "limitations": list(EFFICIENTNET_LIMITATIONS),
            }
        except Exception as exc:
            logger.exception("EfficientNet-B0 inference failure")
            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": None,
                "confidence": None,
                "class_probabilities": None,
                "status": "failed",
                "reason": f"Model inference error ({type(exc).__name__}).",
                "limitations": list(EFFICIENTNET_LIMITATIONS),
            }

    def health_info(self) -> Dict[str, Any]:
        """Return safe model status metadata for health checks."""
        return {
            "name": self.MODEL_DISPLAY_NAME,
            "loaded": self.is_loaded,
            "status": self.status,
            "reason": self.status_reason,
            "input_size": list(self.preprocessing_config.target_size),
            "classes": [self.class_labels[k] for k in sorted(self.class_labels)],
            "last_conv_layer": self.last_conv_layer_name,
        }
