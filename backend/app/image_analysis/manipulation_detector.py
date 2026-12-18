"""Phase 2: Image Manipulation Detection using TensorFlow 2.x / Keras."""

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

DEFAULT_MANIPULATION_LABELS: Dict[str, str] = {
    "0": "authentic",
    "1": "manipulated",
}

MANIPULATION_LIMITATIONS: Tuple[str, ...] = (
    "The manipulation classifier only recognizes tampering patterns represented in its training data.",
    "Routine editing (cropping, color grading, social-media recompression) can trigger false indicators.",
    "Manipulation scores are investigative indicators rather than definitive proof of tampering.",
)


def build_manipulation_classifier_model(
    num_classes: int = 2,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.35,
    weights: Optional[str] = "imagenet",
    trainable_backbone: bool = False,
) -> Any:
    """Construct a lightweight TensorFlow 2.x / Keras MobileNetV2 manipulation classifier.

    Expects inputs scaled to [-1.0, 1.0] (matching MobileNetV2 preprocess_input).
    """
    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    backbone = tf.keras.applications.MobileNetV2(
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

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="image_manipulation_classifier",
    )


class ImageManipulationDetector:
    """Loads an existing trained Keras image manipulation classifier and runs inference."""

    MODEL_DISPLAY_NAME = "Image Manipulation Classifier"

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir: Path = (model_dir or settings.manipulation_dir).resolve()
        self.model: Any = None
        self.model_path: Optional[Path] = None
        self.is_loaded: bool = False
        self.status: str = "uninitialized"
        self.status_reason: Optional[str] = None
        self.class_labels: Dict[int, str] = {
            int(k): v for k, v in DEFAULT_MANIPULATION_LABELS.items()
        }
        self.preprocessing_config: PreprocessingConfig = PreprocessingConfig(
            target_size=(224, 224),
            color_mode="RGB",
            normalization="minus_1_to_1",
        )
        self.positive_label_index: int = 1
        self.last_conv_layer_name: Optional[str] = None

    def _find_checkpoint(self) -> Optional[Path]:
        """Locate the first supported Keras checkpoint in model_dir."""
        if not self.model_dir.exists() or not self.model_dir.is_dir():
            return None

        preferred = (
            "manipulation_detector.keras",
            "manipulation_classifier.keras",
            "model.keras",
            "manipulation_detector.h5",
            "manipulation_classifier.h5",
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
        """Load class_labels.json and preprocessing_config.json / model_meta.json preserving model contract."""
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
                normalization=meta.get("normalization", "minus_1_to_1"),
            )
            if "positive_label_index" in meta:
                self.positive_label_index = int(meta["positive_label_index"])
            if meta.get("last_conv_layer_name"):
                self.last_conv_layer_name = str(meta["last_conv_layer_name"])

    def _detect_last_conv_layer(self) -> Optional[str]:
        """Find the final Conv2D layer in the loaded Keras model for Grad-CAM."""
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
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not inspect Conv2D layer on manipulation model: %s", exc)
        return None

    def load(self) -> bool:
        """Load trained manipulation classifier weights once. Never trains a replacement."""
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            self.is_loaded = False
            self.model = None
            self.model_path = None
            self.status = "weights_missing"
            self.status_reason = (
                f"No trained manipulation classifier found in {self.model_dir.name}/. "
                "Place a trained .keras/.h5 model or run backend/scripts/train_manipulation.py."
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
            logger.info("Loaded manipulation classifier checkpoint: %s", checkpoint.name)
            return True
        except Exception as exc:
            self.is_loaded = False
            self.model = None
            self.model_path = checkpoint
            self.status = "load_failed"
            self.status_reason = (
                f"Failed to load manipulation classifier ({type(exc).__name__}: {exc})."
            )
            logger.exception("Failed loading manipulation classifier from %s", checkpoint)
            return False

    def predict(self, rgb_image: "np.ndarray") -> Dict[str, Any]:
        """Predict manipulation indicators on an RGB uint8 numpy array."""
        if not self.is_loaded or self.model is None:
            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": None,
                "confidence": None,
                "class_probabilities": None,
                "status": "unavailable",
                "reason": self.status_reason or "Manipulation classifier is not loaded.",
                "limitations": list(MANIPULATION_LIMITATIONS),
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
                "limitations": list(MANIPULATION_LIMITATIONS),
            }
        except Exception as exc:
            logger.exception("Manipulation classifier inference failure")
            return {
                "model": self.MODEL_DISPLAY_NAME,
                "predicted_class": None,
                "confidence": None,
                "class_probabilities": None,
                "status": "failed",
                "reason": f"Manipulation inference error ({type(exc).__name__}).",
                "limitations": list(MANIPULATION_LIMITATIONS),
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
