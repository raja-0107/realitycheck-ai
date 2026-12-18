"""Phase 4D: JPEG Compression, Quantization, and Block-Artifact Analysis."""

from __future__ import annotations

import io
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageOps

CANDIDATE_QUALITIES = (60, 70, 75, 80, 85, 90, 95)


def _compute_8x8_blockiness(gray: np.ndarray) -> float:
    """Measure horizontal & vertical 8x8 DCT grid boundary step ratio vs interior steps."""
    h, w = gray.shape
    if h < 16 or w < 16:
        return 1.0

    arr = gray.astype(np.float32)
    h_diffs = np.abs(arr[:, 1:] - arr[:, :-1])
    v_diffs = np.abs(arr[1:, :] - arr[:-1, :])

    x_indices = np.arange(1, w)
    y_indices = np.arange(1, h)

    h_boundary = h_diffs[:, (x_indices % 8 == 0)]
    h_interior = h_diffs[:, (x_indices % 8 != 0)]
    v_boundary = v_diffs[(y_indices % 8 == 0), :]
    v_interior = v_diffs[(y_indices % 8 != 0), :]

    boundary_mean = float(
        (np.mean(h_boundary) + np.mean(v_boundary)) / 2.0
    ) if (h_boundary.size > 0 and v_boundary.size > 0) else 0.0
    interior_mean = float(
        (np.mean(h_interior) + np.mean(v_interior)) / 2.0
    ) if (h_interior.size > 0 and v_interior.size > 0) else 0.0

    if interior_mean <= 1e-4:
        return 1.0
    return round(boundary_mean / interior_mean, 4)


def analyze_jpeg_compression(image_bytes: bytes) -> Dict[str, Any]:
    """Inspect JPEG quantization tables, 8x8 blockiness, and multi-quality recompression curve."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        source_format = (img.format or "UNKNOWN").upper()
        quantization = getattr(img, "quantization", None) or {}
        rgb_img = ImageOps.exif_transpose(img).convert("RGB")

    gray = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
    blockiness_ratio = _compute_8x8_blockiness(gray)

    quant_table_count = len(quantization)
    luma_mean_qstep = None
    chroma_mean_qstep = None
    if 0 in quantization and quantization[0]:
        luma_mean_qstep = round(float(np.mean(quantization[0])), 4)
    if 1 in quantization and quantization[1]:
        chroma_mean_qstep = round(float(np.mean(quantization[1])), 4)

    # Multi-quality recompression sweep to observe minimum residual dip
    rgb_arr = np.asarray(rgb_img, dtype=np.float32)
    quality_curve: List[Dict[str, Any]] = []
    for q in CANDIDATE_QUALITIES:
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as recomp:
            recomp_arr = np.asarray(recomp.convert("RGB"), dtype=np.float32)
        mae = float(np.mean(np.abs(rgb_arr - recomp_arr)))
        quality_curve.append({"quality": q, "mean_absolute_diff": round(mae, 4)})

    closest_match = min(quality_curve, key=lambda item: item["mean_absolute_diff"])

    caveats = [
        "Compression characteristics alone cannot prove tampering; repeated saving, social-media uploads, or resizing alter quantization patterns.",
    ]
    if source_format != "JPEG":
        caveats.append(
            f"Input format is {source_format}; native JPEG quantization tables are absent, though 8x8 blockiness may reflect prior JPEG history."
        )

    indicator_level = "low"
    if blockiness_ratio >= 1.35:
        indicator_level = "elevated"
    elif blockiness_ratio >= 1.15:
        indicator_level = "moderate"

    return {
        "status": "completed",
        "source_format": source_format,
        "native_jpeg_tables_present": source_format == "JPEG" and quant_table_count > 0,
        "quantization_table_count": quant_table_count,
        "luminance_mean_qstep": luma_mean_qstep,
        "chrominance_mean_qstep": chroma_mean_qstep,
        "blockiness_8x8_ratio": blockiness_ratio,
        "closest_recompression_quality": closest_match["quality"],
        "recompression_curve": quality_curve,
        "indicator_level": indicator_level,
        "caveats": caveats,
    }
