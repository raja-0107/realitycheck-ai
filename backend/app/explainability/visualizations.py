"""Phase 8: Explainability visual generation, U-Net overlays, and explanation metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from app.explainability.gradcam import compute_gradcam_heatmap
from app.services.model_registry import ModelRegistry

EXPLAINABILITY_LIMITATIONS = (
    "Grad-CAM highlights image regions that influenced the model's output score; it does not independently prove tampering or synthetic origin.",
    "ELA and Noise visualizations reflect compression and pixel-residual variance, which can also arise from ordinary editing, resizing, or camera processing.",
)

VISUALIZATION_EXPLANATIONS: Dict[str, str] = {
    "original_preview": "Decoded RGB image normalized for side-by-side comparison.",
    "gradcam_heatmap": "Class Activation Map highlighting spatial regions with strongest gradient influence on the model's prediction.",
    "gradcam_overlay": "Grad-CAM heatmap blended over the original image for spatial localization context.",
    "ela_map": "Error Level Analysis map showing pixel-level differences after controlled JPEG recompression.",
    "noise_map": "High-frequency noise residual map revealing regional sensor or compression texture variance.",
    "fft_spectrum_map": "2D Fast Fourier Transform frequency magnitude spectrum highlighting periodic upsampling or filtering peaks.",
    "jpeg_ghost_map": "Multi-quality JPEG ghost map revealing spatial pockets compressed at a different quality history.",
    "copy_move_map": "ORB keypoint self-matching overlay linking spatially coherent cloned regions.",
    "unet_mask": "Suspicious-region segmentation mask produced by trained U-Net weights when available.",
}


def _save_rgb_png(rgb_array: np.ndarray, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_array.astype(np.uint8), mode="RGB").save(
        destination, format="PNG"
    )
    return destination.name


def create_unet_overlay(
    rgb_image: np.ndarray,
    mask_array: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a [0, 1] U-Net probability mask onto the RGB image in purple/magenta tint."""
    h, w = rgb_image.shape[:2]
    resized_mask = cv2.resize(
        mask_array.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
    )
    resized_mask = np.clip(resized_mask, 0.0, 1.0)
    tint = np.zeros_like(rgb_image, dtype=np.float32)
    tint[..., 0] = 168.0  # R (purple-magenta highlight)
    tint[..., 1] = 85.0   # G
    tint[..., 2] = 247.0  # B
    mask_3d = resized_mask[..., None] * alpha
    blended = rgb_image.astype(np.float32) * (1.0 - mask_3d) + tint * mask_3d
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def generate_gradcam_for_registry(
    registry: ModelRegistry,
    rgb_image: np.ndarray,
    artifact_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate Grad-CAM visualizations for loaded EfficientNet-B0 and/or Manipulation models."""
    eff_loaded = registry.efficientnet.is_loaded
    manip_loaded = registry.manipulation.is_loaded

    if not eff_loaded and not manip_loaded:
        return {
            "gradcam_available": False,
            "heatmap_path": None,
            "overlay_path": None,
            "manipulation_heatmap_path": None,
            "manipulation_overlay_path": None,
            "target_model": None,
            "target_layer": None,
            "reason": "Grad-CAM unavailable because no trained classification model is loaded.",
            "explanations": VISUALIZATION_EXPLANATIONS,
            "limitations": list(EXPLAINABILITY_LIMITATIONS),
        }

    primary_result = None
    secondary_result = None

    if eff_loaded:
        primary_result = compute_gradcam_heatmap(
            model=registry.efficientnet.model,
            model_name=registry.efficientnet.MODEL_DISPLAY_NAME,
            rgb_image=rgb_image,
            preprocessing_config=registry.efficientnet.preprocessing_config,
            preferred_layer_name=registry.efficientnet.last_conv_layer_name,
        )

    if manip_loaded:
        manip_cam = compute_gradcam_heatmap(
            model=registry.manipulation.model,
            model_name=registry.manipulation.MODEL_DISPLAY_NAME,
            rgb_image=rgb_image,
            preprocessing_config=registry.manipulation.preprocessing_config,
            preferred_layer_name=registry.manipulation.last_conv_layer_name,
        )
        if primary_result is None or not primary_result.available:
            primary_result = manip_cam
        else:
            secondary_result = manip_cam

    if primary_result is None or not primary_result.available:
        return {
            "gradcam_available": False,
            "heatmap_path": None,
            "overlay_path": None,
            "manipulation_heatmap_path": None,
            "manipulation_overlay_path": None,
            "target_model": primary_result.target_model if primary_result else None,
            "target_layer": primary_result.target_layer if primary_result else None,
            "reason": (
                primary_result.reason
                if primary_result and primary_result.reason
                else "Grad-CAM could not be generated for loaded model."
            ),
            "explanations": VISUALIZATION_EXPLANATIONS,
            "limitations": list(EXPLAINABILITY_LIMITATIONS),
        }

    heatmap_path = None
    overlay_path = None
    manip_heatmap_path = None
    manip_overlay_path = None

    if artifact_dir is not None:
        if primary_result.heatmap_rgb is not None:
            heatmap_path = _save_rgb_png(
                primary_result.heatmap_rgb, artifact_dir / "gradcam_heatmap.png"
            )
        if primary_result.overlay_rgb is not None:
            overlay_path = _save_rgb_png(
                primary_result.overlay_rgb, artifact_dir / "gradcam_overlay.png"
            )
        if secondary_result is not None and secondary_result.available:
            if secondary_result.heatmap_rgb is not None:
                manip_heatmap_path = _save_rgb_png(
                    secondary_result.heatmap_rgb,
                    artifact_dir / "manipulation_gradcam_heatmap.png",
                )
            if secondary_result.overlay_rgb is not None:
                manip_overlay_path = _save_rgb_png(
                    secondary_result.overlay_rgb,
                    artifact_dir / "manipulation_gradcam_overlay.png",
                )

    return {
        "gradcam_available": True,
        "heatmap_path": heatmap_path,
        "overlay_path": overlay_path,
        "manipulation_heatmap_path": manip_heatmap_path,
        "manipulation_overlay_path": manip_overlay_path,
        "target_model": primary_result.target_model,
        "target_layer": primary_result.target_layer,
        "secondary_model": (
            secondary_result.target_model
            if secondary_result and secondary_result.available
            else None
        ),
        "secondary_layer": (
            secondary_result.target_layer
            if secondary_result and secondary_result.available
            else None
        ),
        "reason": None,
        "explanations": VISUALIZATION_EXPLANATIONS,
        "limitations": list(EXPLAINABILITY_LIMITATIONS),
    }
