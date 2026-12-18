"""Phase 4C: Image Noise Residual Analysis using OpenCV and NumPy."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np


def run_noise_analysis(rgb_image: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
    """Estimate high-frequency spatial noise and regional variance using median residual filtering.

    Method:
      1. Convert RGB image to 8-bit luminance grayscale.
      2. Subtract a 3x3 median-filtered denoised estimate to isolate high-frequency noise residuals.
      3. Compute global noise stats, Laplacian sharpness/noise energy, and 8x8 block variance.
      4. Produce an amplified grayscale-to-RGB residual visualization map.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {rgb_image.shape}.")

    gray = cv2.cvtColor(rgb_image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - denoised.astype(np.float32))

    mean_noise = float(np.mean(residual))
    std_noise = float(np.std(residual))
    max_noise = float(np.max(residual))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Evaluate spatial consistency across an 8x8 block grid
    h, w = residual.shape
    rows = min(8, h)
    cols = min(8, w)
    block_h = max(1, h // rows)
    block_w = max(1, w // cols)

    block_stds = []
    for r in range(0, h, block_h):
        for c in range(0, w, block_w):
            patch = residual[r : r + block_h, c : c + block_w]
            if patch.size >= 4:
                block_stds.append(float(np.std(patch)))

    if block_stds:
        block_std_mean = float(np.mean(block_stds))
        block_std_min = float(np.min(block_stds))
        block_std_max = float(np.max(block_stds))
        block_std_cv = (
            float(np.std(block_stds) / block_std_mean)
            if block_std_mean > 1e-4
            else 0.0
        )
    else:
        block_std_mean = block_std_min = block_std_max = block_std_cv = 0.0

    # Generate high-contrast RGB noise map visualization
    p99 = float(np.percentile(residual, 99))
    norm_denom = max(p99, 1.0)
    scaled = np.clip((residual / norm_denom) * 255.0, 0.0, 255.0).astype(np.uint8)
    noise_rgb = cv2.cvtColor(scaled, cv2.COLOR_GRAY2RGB)

    indicator_level = "low"
    if block_std_cv >= 0.85:
        indicator_level = "elevated"
    elif block_std_cv >= 0.50:
        indicator_level = "moderate"

    summary: Dict[str, Any] = {
        "status": "completed",
        "method": "3x3 Median Residual & 8x8 Regional Noise Variance",
        "mean_residual": round(mean_noise, 4),
        "std_residual": round(std_noise, 4),
        "max_residual": round(max_noise, 4),
        "laplacian_variance": round(laplacian_var, 4),
        "regional_block_std": {
            "mean": round(block_std_mean, 4),
            "min": round(block_std_min, 4),
            "max": round(block_std_max, 4),
            "coefficient_of_variation": round(block_std_cv, 4),
        },
        "indicator_level": indicator_level,
        "caveats": [
            "Natural depth-of-field blur, smooth skies, or denoising filters can increase regional noise variation legitimately.",
            "Noise inconsistencies are investigative indicators and not standalone proof of manipulation.",
        ],
    }
    return summary, noise_rgb
