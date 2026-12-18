"""Model-aligned image preprocessing utilities for TensorFlow 2.x / Keras."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Tuple

if TYPE_CHECKING:
    import numpy as np

NormalizationMode = Literal[
    "efficientnet_built_in",  # [0, 255] float32 (Keras EfficientNetB0 applies internal Rescaling)
    "rescale_0_1",            # [0.0, 1.0] float32
    "minus_1_to_1",           # [-1.0, 1.0] float32
]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Exact preprocessing contract required by a trained Keras model."""

    target_size: Tuple[int, int] = (224, 224)  # (width, height)
    color_mode: Literal["RGB", "BGR"] = "RGB"
    normalization: NormalizationMode = "efficientnet_built_in"


def load_rgb_image_from_bytes(image_bytes: bytes) -> "np.ndarray":
    """Decode raw image bytes into an uint8 RGB numpy array (H, W, 3)."""
    import numpy as np

    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required to decode image bytes.") from exc

    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def preprocess_image_array(
    rgb_image: "np.ndarray",
    config: PreprocessingConfig,
) -> "np.ndarray":
    """Prepare an RGB uint8 image array into a batched float32 tensor matching model expectations."""
    import numpy as np
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel image (H, W, 3), received shape {rgb_image.shape}.")

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for image resizing.") from exc

    width, height = config.target_size
    pil_img = Image.fromarray(rgb_image.astype(np.uint8), mode="RGB")
    resized = pil_img.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if config.color_mode == "BGR":
        arr = arr[..., ::-1]

    if config.normalization == "efficientnet_built_in":
        # Keras EfficientNetB0 contains built-in Rescaling(1./255) & Normalization layers.
        pass
    elif config.normalization == "rescale_0_1":
        arr = arr / 255.0
    elif config.normalization == "minus_1_to_1":
        arr = (arr / 127.5) - 1.0
    else:
        raise ValueError(f"Unsupported normalization mode: {config.normalization}")

    return np.expand_dims(arr, axis=0).astype(np.float32)
