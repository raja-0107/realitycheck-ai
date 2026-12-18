"""Phase 8: Model-specific TensorFlow 2.x / Keras Grad-CAM implementation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from app.image_analysis.preprocessing import PreprocessingConfig, preprocess_image_array

logger = logging.getLogger(__name__)


@dataclass
class GradCamResult:
    """Outputs of a single Grad-CAM computation."""

    available: bool
    target_model: str
    target_layer: Optional[str]
    heatmap_normalized: Optional[np.ndarray] = None
    heatmap_rgb: Optional[np.ndarray] = None
    overlay_rgb: Optional[np.ndarray] = None
    reason: Optional[str] = None


def find_target_conv_layer(
    model: Any,
    preferred_layer_name: Optional[str] = None,
) -> Optional[str]:
    """Locate a valid convolutional / 4D spatial layer on the actual Keras model graph."""
    import tensorflow as tf

    if preferred_layer_name and "/" not in preferred_layer_name:
        try:
            layer = model.get_layer(preferred_layer_name)
            if layer is not None:
                return layer.name
        except Exception:
            pass

    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer.name
        if hasattr(layer, "layers"):
            sub = find_target_conv_layer(layer, preferred_layer_name=None)
            if sub:
                return f"{layer.name}/{sub}"

    # Fallback: last layer with a 4D feature-map output before pooling
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        try:
            shape = getattr(layer, "output_shape", None)
            if shape is None and hasattr(layer, "output"):
                shape = tuple(layer.output.shape)
            if isinstance(shape, tuple) and len(shape) == 4:
                return layer.name
        except Exception:
            continue

    return None


def _build_grad_model(model: Any, target_layer_name: str) -> Tuple[Any, Optional[Any]]:
    """Build a Keras sub-graph returning (conv_outputs, predictions) for flat or nested models."""
    import tensorflow as tf

    if "/" not in target_layer_name:
        conv_layer = model.get_layer(target_layer_name)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
        return grad_model, None

    parent_name, child_name = target_layer_name.split("/", 1)
    parent_layer = model.get_layer(parent_name)
    child_layer = parent_layer.get_layer(child_name)
    inner_grad_model = tf.keras.Model(
        inputs=parent_layer.inputs,
        outputs=[child_layer.output, parent_layer.output],
    )
    return inner_grad_model, parent_layer


def render_heatmap_and_overlay(
    rgb_image: np.ndarray,
    normalized_heatmap: np.ndarray,
    alpha: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Upsample a [0, 1] 2D heatmap to image size and render JET heatmap + RGB overlay."""
    h, w = rgb_image.shape[:2]
    resized = cv2.resize(
        normalized_heatmap.astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    resized = np.clip(resized, 0.0, 1.0)
    heatmap_u8 = (resized * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    base = rgb_image.astype(np.float32)
    overlay = ((1.0 - alpha) * base + alpha * heatmap_rgb.astype(np.float32))
    overlay_u8 = np.clip(overlay, 0.0, 255.0).astype(np.uint8)
    return heatmap_rgb, overlay_u8


def compute_gradcam_heatmap(
    model: Any,
    model_name: str,
    rgb_image: np.ndarray,
    preprocessing_config: PreprocessingConfig,
    preferred_layer_name: Optional[str] = None,
    class_index: Optional[int] = None,
) -> GradCamResult:
    """Compute a genuine TensorFlow GradientTape Grad-CAM heatmap for a loaded Keras model."""
    import tensorflow as tf

    if model is None:
        return GradCamResult(
            available=False,
            target_model=model_name,
            target_layer=None,
            reason=f"{model_name} is not loaded.",
        )

    target_layer = find_target_conv_layer(
        model, preferred_layer_name=preferred_layer_name
    )
    if not target_layer:
        return GradCamResult(
            available=False,
            target_model=model_name,
            target_layer=None,
            reason=f"No compatible convolutional layer found in {model_name}.",
        )

    batch = preprocess_image_array(rgb_image, preprocessing_config)
    input_tensor = tf.convert_to_tensor(batch, dtype=tf.float32)

    try:
        grad_model, parent_layer = _build_grad_model(model, target_layer)

        with tf.GradientTape() as tape:
            if parent_layer is None:
                conv_outputs, predictions = grad_model(input_tensor, training=False)
            else:
                # Two-part forward pass through nested backbone + top classifier head
                conv_outputs, backbone_out = grad_model(input_tensor, training=False)
                x = backbone_out
                passed_parent = False
                for layer in model.layers:
                    if layer.name == parent_layer.name:
                        passed_parent = True
                        continue
                    if passed_parent:
                        x = layer(x, training=False)
                predictions = x

            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]

            pred_shape = predictions.shape
            if len(pred_shape) == 2 and pred_shape[-1] == 1:
                target_score = predictions[:, 0]
            else:
                chosen_idx = (
                    int(class_index)
                    if class_index is not None
                    else int(tf.argmax(predictions[0]).numpy())
                )
                target_score = predictions[:, chosen_idx]

        grads = tape.gradient(target_score, conv_outputs)
        if grads is None:
            return GradCamResult(
                available=False,
                target_model=model_name,
                target_layer=target_layer,
                reason="Gradients with respect to target convolutional layer were None.",
            )

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]
        cam = tf.linalg.matvec(conv_map, pooled_grads)
        cam = tf.maximum(cam, 0.0)
        cam_np = cam.numpy().astype(np.float32)

        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        heatmap_rgb, overlay_rgb = render_heatmap_and_overlay(rgb_image, cam_np)
        return GradCamResult(
            available=True,
            target_model=model_name,
            target_layer=target_layer,
            heatmap_normalized=cam_np,
            heatmap_rgb=heatmap_rgb,
            overlay_rgb=overlay_rgb,
        )
    except Exception as exc:
        logger.exception("Grad-CAM failed for %s (%s)", model_name, target_layer)
        return GradCamResult(
            available=False,
            target_model=model_name,
            target_layer=target_layer,
            reason=f"Grad-CAM computation failed ({type(exc).__name__}).",
        )
