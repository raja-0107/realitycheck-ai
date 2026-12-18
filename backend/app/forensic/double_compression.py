"""JPEG Double-Compression & Spatial Ghost Map Analyzer."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

GHOST_QUALITIES = (55, 65, 70, 75, 80, 85, 90, 95, 98)


def run_double_compression_analysis(image_bytes: bytes) -> Tuple[Dict[str, Any], np.ndarray]:
    """Scan multi-quality JPEG recompression residuals to detect spliced compression ghosts.

    When an image (or an edited patch pasted into it) was previously saved at a lower
    JPEG quality Q_prev and later re-saved at Q_curr, recompressing at Q_prev produces a
    distinct localized residual trough compared to the rest of the image.
    """
    with Image.open(io.BytesIO(image_bytes)) as src:
        source_format = (src.format or "UNKNOWN").upper()
        rgb_img = ImageOps.exif_transpose(src).convert("RGB")

    # Downsample very large images for fast block-grid ghost scanning
    max_side = 1024
    w, h = rgb_img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        work_img = rgb_img.resize(
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            Image.Resampling.BILINEAR,
        )
    else:
        work_img = rgb_img

    orig_arr = np.asarray(work_img, dtype=np.float32)
    wh, ww = orig_arr.shape[:2]

    # Spatial 8x8 tile grid to detect regional compression history divergence
    grid_rows, grid_cols = 8, 8
    step_r = max(1, wh // grid_rows)
    step_c = max(1, ww // grid_cols)

    quality_residuals: List[Dict[str, Any]] = []
    tile_errors_per_q: Dict[int, List[float]] = {}
    diff_maps: Dict[int, np.ndarray] = {}

    for q in GHOST_QUALITIES:
        buf = io.BytesIO()
        work_img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as recomp:
            rec_arr = np.asarray(recomp.convert("RGB"), dtype=np.float32)

        per_px_diff = np.mean(np.abs(orig_arr - rec_arr), axis=2)
        diff_maps[q] = per_px_diff

        tiles: List[float] = []
        for r in range(0, wh, step_r):
            for c in range(0, ww, step_c):
                patch = per_px_diff[r : r + step_r, c : c + step_c]
                if patch.size > 0:
                    tiles.append(float(np.mean(patch)))
        tile_errors_per_q[q] = tiles

        p10 = float(np.percentile(tiles, 10)) if tiles else 0.0
        p90 = float(np.percentile(tiles, 90)) if tiles else 0.0
        spread_ratio = round(p90 / max(p10, 0.15), 4)
        quality_residuals.append(
            {
                "quality": q,
                "mean_residual": round(float(np.mean(per_px_diff)), 4),
                "tile_p10": round(p10, 4),
                "tile_p90": round(p90, 4),
                "spatial_ghost_ratio": spread_ratio,
            }
        )

    # Best-fit ghost quality = quality with highest spatial contrast ratio among lower/mid residuals
    best_ghost = max(quality_residuals, key=lambda item: item["spatial_ghost_ratio"])
    best_q = int(best_ghost["quality"])
    ghost_contrast_ratio = float(best_ghost["spatial_ghost_ratio"])

    # Detect non-monotonic dip in global curve (classic signature of double JPEG compression)
    means = [item["mean_residual"] for item in quality_residuals]
    local_minima_qualities: List[int] = []
    for idx in range(1, len(means) - 1):
        if means[idx] < means[idx - 1] * 0.97 and means[idx] <= means[idx + 1]:
            local_minima_qualities.append(int(quality_residuals[idx]["quality"]))

    double_compression_detected = (
        source_format == "JPEG"
        and (len(local_minima_qualities) > 0 or ghost_contrast_ratio >= 2.4)
    )

    # Build normalized ghost map visualization at best_q (inverted low-error pockets glow warm)
    chosen_map = diff_maps[best_q]
    # Smooth slightly with 7x7 box filter to emphasize coherent spliced blocks over pixel noise
    smoothed = cv2.blur(chosen_map.astype(np.float32), (7, 7))
    vmax = float(np.percentile(smoothed, 98))
    norm = np.clip(smoothed / max(vmax, 1.0), 0.0, 1.0)
    # Invert so lower residual pockets (compression ghosts) highlight brightly in magma colormap
    ghost_u8 = np.clip((1.0 - norm) * 255.0, 0.0, 255.0).astype(np.uint8)
    ghost_bgr = cv2.applyColorMap(ghost_u8, cv2.COLORMAP_VIRIDIS)
    ghost_rgb = cv2.cvtColor(ghost_bgr, cv2.COLOR_BGR2RGB)

    indicator_level = "low"
    if source_format == "JPEG" and (ghost_contrast_ratio >= 2.6 or (local_minima_qualities and ghost_contrast_ratio >= 1.9)):
        indicator_level = "elevated"
    elif ghost_contrast_ratio >= 1.9 or len(local_minima_qualities) > 0:
        indicator_level = "moderate"

    summary: Dict[str, Any] = {
        "status": "completed",
        "method": "Multi-Quality JPEG Ghost & Residual Dip Sweep",
        "source_format": source_format,
        "peak_ghost_quality": best_q,
        "ghost_contrast_ratio": round(ghost_contrast_ratio, 4),
        "local_minima_qualities": local_minima_qualities,
        "double_compression_suspected": double_compression_detected,
        "quality_sweep": quality_residuals,
        "indicator_level": indicator_level,
        "caveats": [
            "JPEG ghost contrast can also occur in clean images containing large flat sky/wall regions versus textured foliage.",
            "Non-JPEG inputs (PNG/WEBP) show synthetic recompression contrast unless they were previously exported from JPEG.",
        ],
    }
    return summary, ghost_rgb
