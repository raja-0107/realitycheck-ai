"""Phase 4A: Error Level Analysis (ELA) for JPEG recompression inconsistency inspection."""

from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageOps


def run_error_level_analysis(
    image_bytes: bytes,
    quality: int = 90,
    scale_factor: float = 15.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Perform Error Level Analysis by recompressing at a fixed JPEG quality.

    Returns:
        (summary_dict, ela_rgb_uint8_array)
    """
    if not (10 <= quality <= 99):
        raise ValueError("ELA JPEG quality must be between 10 and 99.")

    with Image.open(io.BytesIO(image_bytes)) as src:
        original_format = (src.format or "UNKNOWN").upper()
        rgb_img = ImageOps.exif_transpose(src).convert("RGB")

    recompressed_buf = io.BytesIO()
    rgb_img.save(recompressed_buf, format="JPEG", quality=quality)
    recompressed_buf.seek(0)

    with Image.open(recompressed_buf) as recomp_img:
        diff_img = ImageChops.difference(rgb_img, recomp_img.convert("RGB"))

    diff_arr = np.asarray(diff_img, dtype=np.float32)
    per_pixel_mean = np.mean(diff_arr, axis=2)

    mean_error = float(np.mean(diff_arr))
    max_error = float(np.max(diff_arr))
    std_error = float(np.std(diff_arr))
    p95_error = float(np.percentile(per_pixel_mean, 95))

    # Measure spatial uniformity across a 4x4 grid to spot localized recompression differences
    h, w = per_pixel_mean.shape
    grid_means = []
    step_h = max(1, h // 4)
    step_w = max(1, w // 4)
    for r in range(0, h, step_h):
        for c in range(0, w, step_w):
            patch = per_pixel_mean[r : r + step_h, c : c + step_w]
            if patch.size > 0:
                grid_means.append(float(np.mean(patch)))

    global_grid_mean = float(np.mean(grid_means)) if grid_means else 0.0
    max_grid_mean = float(np.max(grid_means)) if grid_means else 0.0
    regional_ratio = (
        round(max_grid_mean / global_grid_mean, 4)
        if global_grid_mean > 1e-4
        else 1.0
    )

    high_diff_threshold = max(15.0, mean_error + 2.5 * std_error)
    high_difference_ratio = float(np.mean(per_pixel_mean >= high_diff_threshold))

    # Generate visual ELA map (auto-amplified if raw differences are subtle)
    if max_error > 0:
        dynamic_scale = min(max(scale_factor, 255.0 / max(max_error, 1.0) * 0.75), 40.0)
    else:
        dynamic_scale = scale_factor
    ela_visual = np.clip(diff_arr * dynamic_scale, 0.0, 255.0).astype(np.uint8)

    caveats = [
        "ELA highlights JPEG recompression differences, which are investigative indicators and not proof of manipulation.",
    ]
    if original_format != "JPEG":
        caveats.append(
            f"Input format is {original_format} (non-JPEG); ELA compares against a fresh JPEG re-encode without prior JPEG quantization history."
        )

    indicator_level = "low"
    if original_format == "JPEG" and (regional_ratio >= 2.2 or high_difference_ratio >= 0.06):
        indicator_level = "elevated"
    elif regional_ratio >= 1.6 or high_difference_ratio >= 0.03:
        indicator_level = "moderate"

    summary: Dict[str, Any] = {
        "status": "completed",
        "source_format": original_format,
        "recompress_quality": quality,
        "mean_error": round(mean_error, 4),
        "max_error": round(max_error, 4),
        "std_error": round(std_error, 4),
        "p95_error": round(p95_error, 4),
        "regional_variance_ratio": regional_ratio,
        "high_difference_ratio": round(high_difference_ratio, 6),
        "indicator_level": indicator_level,
        "caveats": caveats,
    }
    return summary, ela_visual
