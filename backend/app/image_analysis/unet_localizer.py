"""Optional U-Net Suspicious-Region Localization (strictly gated on real trained weights)."""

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


def build_unet_localization_model(
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    base_filters: int = 32,
) -> Any:
    """Construct a compact TensorFlow 2.x / Keras U-Net segmentation architecture."""
    import tensorflow as tf

    def conv_block(x: Any, filters: int, prefix: str) -> Any:
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu", name=f"{prefix}_conv1"
        )(x)
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu", name=f"{prefix}_conv2"
        )(x)
        return x

    inputs = tf.keras.Input(shape=input_shape, name="image_input")
    c1 = conv_block(inputs, base_filters, "enc1")
    p1 = tf.keras.layers.MaxPooling2D((2, 2), name="pool1")(c1)

    c2 = conv_block(p1, base_filters * 2, "enc2")
    p2 = tf.keras.layers.MaxPooling2D((2, 2), name="pool2")(c2)

    c3 = conv_block(p2, base_filters * 4, "enc3")
    p3 = tf.keras.layers.MaxPooling2D((2, 2), name="pool3")(c3)

    bn = conv_block(p3, base_filters * 8, "bottleneck")

    u3 = tf.keras.layers.UpSampling2D((2, 2), name="up3")(bn)
    u3 = tf.keras.layers.Concatenate(name="concat3")([u3, c3])
    d3 = conv_block(u3, base_filters * 4, "dec3")

    u2 = tf.keras.layers.UpSampling2D((2, 2), name="up2")(d3)
    u2 = tf.keras.layers.Concatenate(name="concat2")([u2, c2])
    d2 = conv_block(u2, base_filters * 2, "dec2")

    u1 = tf.keras.layers.UpSampling2D((2, 2), name="up1")(d2)
    u1 = tf.keras.layers.Concatenate(name="concat1")([u1, c1])
    d1 = conv_block(u1, base_filters, "dec1")

    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid", name="mask_output")(d1)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="unet_region_localizer")


class UNetRegionLocalizer:
    """Runs suspicious-region mask generation ONLY when actual trained U-Net weights exist."""

    MODEL_DISPLAY_NAME = "U-Net Region Localizer"

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.model_dir: Path = (model_dir or settings.unet_dir).resolve()
        self.model: Any = None
        self.model_path: Optional[Path] = None
        self.is_loaded: bool = False
        self.status: str = "uninitialized"
        self.status_reason: Optional[str] = None
        self.mask_threshold: float = 0.5
        self.preprocessing_config: PreprocessingConfig = PreprocessingConfig(
            target_size=(256, 256),
            color_mode="RGB",
            normalization="rescale_0_1",
        )

    def _find_checkpoint(self) -> Optional[Path]:
        if not self.model_dir.exists() or not self.model_dir.is_dir():
            return None

        for name in (
            "unet_detector.keras",
            "unet_localizer.keras",
            "model.keras",
            "unet_detector.h5",
            "unet_localizer.h5",
            "model.h5",
        ):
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
        meta_file = None
        for candidate_name in ("preprocessing_config.json", "model_meta.json"):
            candidate = self.model_dir / candidate_name
            if candidate.is_file():
                meta_file = candidate
                break

        if meta_file is not None:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            raw_size = meta.get("input_size") or meta.get("image_size") or [256, 256]
            if isinstance(raw_size, int):
                input_size = [raw_size, raw_size]
            else:
                input_size = list(raw_size)
            self.preprocessing_config = PreprocessingConfig(
                target_size=(int(input_size[0]), int(input_size[1])),
                color_mode=meta.get("color_mode", "RGB"),
                normalization=meta.get("normalization", "rescale_0_1"),
            )
            if "mask_threshold" in meta:
                self.mask_threshold = float(meta["mask_threshold"])

    def load(self) -> bool:
        """Load trained U-Net weights if present; never uses random weights."""
        checkpoint = self._find_checkpoint()
        if checkpoint is None:
            self.is_loaded = False
            self.model = None
            self.model_path = None
            self.status = "weights_missing"
            self.status_reason = (
                "Optional U-Net localization weights are not present in trained_models/unet/; "
                "region localization is disabled."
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

            in_shape = getattr(loaded_model, "input_shape", None)
            out_shape = getattr(loaded_model, "output_shape", None)
            if not isinstance(in_shape, (list, tuple)) or len(in_shape) != 4:
                raise ValueError(f"Expected 4D image input shape, found {in_shape}")
            if not isinstance(out_shape, (list, tuple)) or len(out_shape) != 4:
                raise ValueError(f"Expected 4D segmentation mask output shape, found {out_shape}")
            if in_shape[3] not in (None, 3):
                raise ValueError(f"Expected 3-channel RGB/BGR input, found {in_shape[3]} channels")
            if in_shape[1] and in_shape[2]:
                model_size = (int(in_shape[2]), int(in_shape[1]))
                if model_size != self.preprocessing_config.target_size:
                    self.preprocessing_config = PreprocessingConfig(
                        target_size=model_size,
                        color_mode=self.preprocessing_config.color_mode,
                        normalization=self.preprocessing_config.normalization,
                    )

            self.model = loaded_model
            self.model_path = checkpoint
            self.is_loaded = True
            self.status = "loaded"
            self.status_reason = None
            logger.info("Loaded optional U-Net localizer checkpoint: %s", checkpoint.name)
            return True
        except Exception as exc:
            self.is_loaded = False
            self.model = None
            self.model_path = checkpoint
            self.status = "load_failed"
            self.status_reason = f"Failed to load U-Net checkpoint ({type(exc).__name__}: {exc})."
            logger.exception("Failed loading optional U-Net model from %s", checkpoint)
            return False

    def localize(self, rgb_image: "np.ndarray") -> Dict[str, Any]:
        """Generate a suspicious-region probability mask when trained weights are loaded."""
        if not self.is_loaded or self.model is None:
            return {
                "unet_available": False,
                "status": "unavailable",
                "reason": self.status_reason or "U-Net trained weights are unavailable.",
                "mask_array": None,
                "suspicious_area_ratio": None,
                "max_mask_score": None,
            }

        try:
            import numpy as np

            batch = preprocess_image_array(rgb_image, self.preprocessing_config)
            raw_mask = self.model(batch, training=False)
            mask = np.asarray(raw_mask, dtype=np.float32).squeeze()
            if mask.ndim != 2:
                mask = mask[..., 0] if mask.ndim == 3 else mask.reshape(
                    self.preprocessing_config.target_size[1],
                    self.preprocessing_config.target_size[0],
                )
            mask = np.clip(mask, 0.0, 1.0)
            suspicious_ratio = float(np.mean(mask >= self.mask_threshold))
            return {
                "unet_available": True,
                "status": "completed",
                "reason": None,
                "mask_array": mask,
                "suspicious_area_ratio": round(suspicious_ratio, 6),
                "max_mask_score": round(float(np.max(mask)), 6),
            }
        except Exception as exc:
            logger.exception("U-Net localization inference failure")
            return {
                "unet_available": False,
                "status": "failed",
                "reason": f"U-Net inference error ({type(exc).__name__}).",
                "mask_array": None,
                "suspicious_area_ratio": None,
                "max_mask_score": None,
            }

    def health_info(self) -> Dict[str, Any]:
        """Return safe U-Net status metadata."""
        return {
            "name": self.MODEL_DISPLAY_NAME,
            "loaded": self.is_loaded,
            "status": self.status,
            "reason": self.status_reason,
            "optional": True,
            "input_size": list(self.preprocessing_config.target_size),
        }
