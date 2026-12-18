"""Side-by-Side Media & Metadata Diff Lab Engine.

Compares two versions of an Image, Audio, or Video file across cryptographic identity,
EXIF/XMP/PNG/ID3/RIFF/Vorbis/Container metadata, C2PA Content Credentials, AI/Editing tool
attribution, and pixel-level / ELA / acoustic differences.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.attribution.c2pa_verifier import verify_c2pa_credentials
from app.attribution.metadata_extractor import (
    _detect_container_format,
    extract_audio_metadata_attribution,
    extract_image_metadata,
    extract_video_metadata_attribution,
)
from app.attribution.tool_database import (
    AI_GENERATION_TOOLS,
    EDITING_APPLICATIONS,
    match_tool_signatures,
)


def _infer_media_kind(raw_bytes: bytes, filename: str) -> str:
    fmt = _detect_container_format(raw_bytes)
    ext = Path(filename or "").suffix.lower()
    if fmt in {"JPEG", "PNG", "WEBP"} or ext in {".jpg", ".jpeg", ".png", ".webp"}:
        return "image"
    if fmt in {"MP3", "WAV", "FLAC", "M4A", "AAC", "OGG"} or ext in {
        ".mp3",
        ".wav",
        ".flac",
        ".m4a",
        ".aac",
        ".ogg",
    }:
        return "audio"
    if fmt in {"MP4", "AVI", "MOV", "MKV", "WEBM"} or ext in {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
    }:
        return "video"
    return "image"


def _flatten_metadata_tags(meta: Dict[str, Any], media_kind: str) -> Dict[str, str]:
    flat: Dict[str, str] = {}

    def _add_map(prefix: str, mapping: Any) -> None:
        if not isinstance(mapping, dict):
            return
        for k, v in mapping.items():
            if v is None or v == "" or v == {} or v == []:
                continue
            val_str = str(v)
            if len(val_str) > 320:
                val_str = val_str[:317] + "..."
            flat[f"{prefix}.{k}"] = val_str

    if media_kind == "image":
        _add_map("EXIF", meta.get("exif_fields"))
        _add_map("XMP", meta.get("xmp_summary"))
        _add_map("PNG", meta.get("png_text_chunks"))
        if meta.get("jpeg_comments"):
            flat["JPEG.comments"] = "; ".join(str(c) for c in meta["jpeg_comments"][:5])
    elif media_kind == "audio":
        _add_map("ID3", meta.get("id3_tags"))
        _add_map("RIFF", meta.get("riff_tags"))
        _add_map("Vorbis", meta.get("vorbis_tags"))
        _add_map("Container", meta.get("format_tags"))
        _add_map("AudioStream", meta.get("audio_stream"))
        _add_map("XMP", meta.get("xmp_summary"))
    else:
        _add_map("Container", meta.get("format_tags"))
        _add_map("VideoStream", meta.get("video_stream"))
        _add_map("AudioStream", meta.get("audio_stream"))
        _add_map("XMP", meta.get("xmp_summary"))

    return flat


def _extract_profile(raw_bytes: bytes, filename: str, media_kind: str) -> Dict[str, Any]:
    if media_kind == "image":
        meta = extract_image_metadata(raw_bytes, filename=filename)
        c2pa = verify_c2pa_credentials(raw_bytes=raw_bytes, filename=filename, media_type="image")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            suffix = Path(filename or "").suffix or (".mp3" if media_kind == "audio" else ".mp4")
            tmp_file = Path(tmp) / f"diff_sample{suffix}"
            tmp_file.write_bytes(raw_bytes)
            if media_kind == "audio":
                meta = extract_audio_metadata_attribution(tmp_file, original_filename=filename)
            else:
                meta = extract_video_metadata_attribution(tmp_file, original_filename=filename)
            c2pa = verify_c2pa_credentials(
                raw_bytes=raw_bytes,
                file_path=tmp_file,
                filename=filename,
                media_type=media_kind,
            )

    fields = dict(meta.get("searchable_fields") or {})
    ai_matches = match_tool_signatures(media_kind, fields, AI_GENERATION_TOOLS)
    ed_matches = match_tool_signatures(media_kind, fields, EDITING_APPLICATIONS)

    return {
        "filename": filename,
        "media_type": media_kind,
        "format": meta.get("container_format") or _detect_container_format(raw_bytes),
        "file_size_bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "flat_tags": _flatten_metadata_tags(meta, media_kind),
        "c2pa_status": c2pa.get("status", "NOT_FOUND"),
        "c2pa_verified": bool(c2pa.get("verified")),
        "c2pa_claim_generator": c2pa.get("claim_generator"),
        "ai_tool": ai_matches[0].tool_name if ai_matches else "Unknown",
        "ai_tool_status": ai_matches[0].match_strength if ai_matches else "UNKNOWN",
        "editing_app": ed_matches[0].tool_name if ed_matches else "Unknown",
        "editing_app_status": ed_matches[0].match_strength if ed_matches else "UNKNOWN",
        "meta": meta,
    }


def _to_png_data_url(rgb_array: Any) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buf, format="PNG", optimize=True)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _compute_image_pixel_diff(
    left_bytes: bytes,
    right_bytes: bytes,
    max_preview_edge: int = 840,
) -> Dict[str, Any]:
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError:
        return {"available": False, "reason": "Pillow/OpenCV not installed in runtime."}

    with Image.open(io.BytesIO(left_bytes)) as img_l:
        left_rgb_pil = ImageOps.exif_transpose(img_l).convert("RGB")
        lw, lh = left_rgb_pil.size
    with Image.open(io.BytesIO(right_bytes)) as img_r:
        right_rgb_pil = ImageOps.exif_transpose(img_r).convert("RGB")
        rw, rh = right_rgb_pil.size

    dimension_mismatch = (lw, lh) != (rw, rh)

    # Bound preview/diff canvas size cleanly so payloads remain responsive
    target_w, target_h = lw, lh
    if max(target_w, target_h) > max_preview_edge:
        scale = max_preview_edge / float(max(target_w, target_h))
        target_w = max(16, int(round(target_w * scale)))
        target_h = max(16, int(round(target_h * scale)))

    left_work = left_rgb_pil.resize((target_w, target_h), Image.Resampling.BILINEAR)
    right_work = right_rgb_pil.resize((target_w, target_h), Image.Resampling.BILINEAR)

    arr_l = np.asarray(left_work, dtype=np.float32)
    arr_r = np.asarray(right_work, dtype=np.float32)

    abs_diff = np.abs(arr_l - arr_r)
    gray_diff = np.mean(abs_diff, axis=2)

    mae = float(np.mean(abs_diff))
    mse = float(np.mean(abs_diff ** 2))
    rmse = float(math.sqrt(mse))
    psnr = float(20.0 * math.log10(255.0 / rmse)) if rmse > 1e-6 else 99.99

    # Structural Similarity (SSIM) on luminance
    g_l = cv2.cvtColor(arr_l.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_r = cv2.cvtColor(arr_r.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_l = cv2.GaussianBlur(g_l, (11, 11), 1.5)
    mu_r = cv2.GaussianBlur(g_r, (11, 11), 1.5)
    sigma_l2 = cv2.GaussianBlur(g_l ** 2, (11, 11), 1.5) - mu_l ** 2
    sigma_r2 = cv2.GaussianBlur(g_r ** 2, (11, 11), 1.5) - mu_r ** 2
    sigma_lr = cv2.GaussianBlur(g_l * g_r, (11, 11), 1.5) - mu_l * mu_r
    ssim_map = ((2.0 * mu_l * mu_r + c1) * (2.0 * sigma_lr + c2)) / (
        (mu_l ** 2 + mu_r ** 2 + c1) * (sigma_l2 + sigma_r2 + c2) + 1e-8
    )
    ssim_score = float(np.clip(np.mean(ssim_map), -1.0, 1.0))

    changed_pixel_ratio = float(np.mean(gray_diff >= 12.0))
    max_pixel_diff = float(np.max(gray_diff))

    # Colorized amplified Pixel Diff Heatmap
    amplified = np.clip(gray_diff * 4.5, 0.0, 255.0).astype(np.uint8)
    diff_bgr = cv2.applyColorMap(amplified, cv2.COLORMAP_INFERNO)
    diff_rgb = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2RGB)

    # ELA Residual Delta Visualization between Left & Right
    ela_delta_b64: Optional[str] = None
    ela_mean_delta: Optional[float] = None
    try:
        from app.forensic.ela import run_error_level_analysis

        ela_sum_l, ela_map_l = run_error_level_analysis(left_bytes)
        ela_sum_r, ela_map_r = run_error_level_analysis(right_bytes)
        ela_l_resized = cv2.resize(ela_map_l, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        ela_r_resized = cv2.resize(ela_map_r, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        ela_delta = np.mean(
            np.abs(ela_l_resized.astype(np.float32) - ela_r_resized.astype(np.float32)),
            axis=2,
        )
        ela_amp = np.clip(ela_delta * 2.5, 0.0, 255.0).astype(np.uint8)
        ela_rgb = cv2.cvtColor(cv2.applyColorMap(ela_amp, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)
        ela_delta_b64 = _to_png_data_url(ela_rgb)
        ela_mean_delta = round(
            float(ela_sum_r.get("mean_error", 0.0)) - float(ela_sum_l.get("mean_error", 0.0)),
            4,
        )
    except Exception:
        pass

    return {
        "available": True,
        "left_dimensions": f"{lw}x{lh}",
        "right_dimensions": f"{rw}x{rh}",
        "dimension_mismatch": dimension_mismatch,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "psnr_db": round(psnr, 2),
        "ssim": round(ssim_score, 4),
        "max_pixel_diff": round(max_pixel_diff, 2),
        "changed_pixel_ratio": round(changed_pixel_ratio, 6),
        "ela_mean_delta": ela_mean_delta,
        "left_preview_data_url": _to_png_data_url(arr_l.astype(np.uint8)),
        "right_preview_data_url": _to_png_data_url(arr_r.astype(np.uint8)),
        "pixel_diff_heatmap_data_url": _to_png_data_url(diff_rgb),
        "ela_delta_data_url": ela_delta_b64,
    }


def _compute_audio_diff(
    left_meta: Dict[str, Any],
    right_meta: Dict[str, Any],
    left_bytes: bytes,
    right_bytes: bytes,
    left_name: str,
    right_name: str,
) -> Dict[str, Any]:
    l_stream = left_meta.get("audio_stream") or {}
    r_stream = right_meta.get("audio_stream") or {}
    duration_l = left_meta.get("duration_seconds")
    duration_r = right_meta.get("duration_seconds")
    duration_delta = (
        round(float(duration_r) - float(duration_l), 3)
        if duration_l is not None and duration_r is not None
        else None
    )

    spectral_delta: Dict[str, Any] = {}
    try:
        from app.audio_analysis.features import analyze_audio_noise, extract_spectral_and_mfcc
        from app.audio_analysis.metadata import load_audio_samples

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / (Path(left_name).name or "a.wav")
            p2 = Path(tmp) / (Path(right_name).name or "b.wav")
            p1.write_bytes(left_bytes)
            p2.write_bytes(right_bytes)
            s1, sr1 = load_audio_samples(p1, target_sr=16000)
            s2, sr2 = load_audio_samples(p2, target_sr=16000)
            sp1 = extract_spectral_and_mfcc(s1, sample_rate=sr1)["summary"]
            sp2 = extract_spectral_and_mfcc(s2, sample_rate=sr2)["summary"]
            n1 = analyze_audio_noise(s1, sr1)
            n2 = analyze_audio_noise(s2, sr2)
            c1 = float((sp1.get("spectral_centroid_hz") or {}).get("mean") or 0.0)
            c2 = float((sp2.get("spectral_centroid_hz") or {}).get("mean") or 0.0)
            spectral_delta = {
                "dsp_available": True,
                "left_centroid_hz": round(c1, 2),
                "right_centroid_hz": round(c2, 2),
                "centroid_delta_hz": round(c2 - c1, 2),
                "left_snr_db": n1.get("snr_estimate_db"),
                "right_snr_db": n2.get("snr_estimate_db"),
            }
    except Exception:
        spectral_delta = {"dsp_available": False}

    return {
        "available": True,
        "left_stream": l_stream,
        "right_stream": r_stream,
        "duration_delta_seconds": duration_delta,
        **spectral_delta,
    }


def compare_media_files(
    left_bytes: bytes,
    left_filename: str,
    right_bytes: bytes,
    right_filename: str,
    include_visual_diff: bool = True,
) -> Dict[str, Any]:
    """Run Side-by-Side Media & Metadata Diff comparison between two files."""
    if not left_bytes or not right_bytes:
        raise ValueError("Both comparison files must be non-empty.")

    left_kind = _infer_media_kind(left_bytes, left_filename)
    right_kind = _infer_media_kind(right_bytes, right_filename)

    left_profile = _extract_profile(left_bytes, left_filename, left_kind)
    right_profile = _extract_profile(right_bytes, right_filename, right_kind)

    left_tags: Dict[str, str] = left_profile.pop("flat_tags")
    right_tags: Dict[str, str] = right_profile.pop("flat_tags")
    left_meta = left_profile.pop("meta")
    right_meta = right_profile.pop("meta")

    left_keys = set(left_tags.keys())
    right_keys = set(right_tags.keys())

    added = [{"key": k, "value": right_tags[k]} for k in sorted(right_keys - left_keys)]
    removed = [{"key": k, "value": left_tags[k]} for k in sorted(left_keys - right_keys)]
    modified = [
        {"key": k, "left_value": left_tags[k], "right_value": right_tags[k]}
        for k in sorted(left_keys & right_keys)
        if left_tags[k] != right_tags[k]
    ]
    unchanged_count = len(
        [k for k in (left_keys & right_keys) if left_tags[k] == right_tags[k]]
    )

    identical_bytes = left_profile["sha256"] == right_profile["sha256"]
    size_delta = right_profile["file_size_bytes"] - left_profile["file_size_bytes"]

    visual_diff: Optional[Dict[str, Any]] = None
    audio_diff: Optional[Dict[str, Any]] = None

    if include_visual_diff and left_kind == "image" and right_kind == "image":
        visual_diff = _compute_image_pixel_diff(left_bytes, right_bytes)
    elif left_kind == "audio" and right_kind == "audio":
        audio_diff = _compute_audio_diff(
            left_meta,
            right_meta,
            left_bytes,
            right_bytes,
            left_filename,
            right_filename,
        )

    notes: List[str] = []
    if identical_bytes:
        notes.append("Files are bit-for-bit identical (matching SHA-256 cryptographic digests).")
    else:
        notes.append(
            f"SHA-256 digests differ ({size_delta:+} bytes difference between right and left asset)."
        )

    if removed:
        notes.append(f"{len(removed)} metadata tag(s) present in Left were stripped in Right.")
    if added:
        notes.append(f"{len(added)} new metadata tag(s) appeared in Right.")
    if modified:
        notes.append(f"{len(modified)} shared metadata tag(s) changed value between Left and Right.")

    c2pa_stripped = left_profile["c2pa_status"] != "NOT_FOUND" and right_profile["c2pa_status"] == "NOT_FOUND"
    if c2pa_stripped:
        notes.append("C2PA Content Credentials present in Left were removed in Right.")

    if visual_diff and visual_diff.get("available"):
        ratio_pct = float(visual_diff["changed_pixel_ratio"]) * 100.0
        if visual_diff["dimension_mismatch"]:
            notes.append(
                f"Image dimensions differ ({visual_diff['left_dimensions']} vs {visual_diff['right_dimensions']}); aligned Right to Left canvas for visual diff."
            )
        notes.append(
            f"Visual structural similarity SSIM={visual_diff['ssim']:.4f}, PSNR={visual_diff['psnr_db']:.2f} dB, changed pixels (>12 intensity delta)={ratio_pct:.2f}%."
        )

    return {
        "status": "completed",
        "media_types_match": left_kind == right_kind,
        "identical_bytes": identical_bytes,
        "file_size_delta_bytes": size_delta,
        "left": left_profile,
        "right": right_profile,
        "metadata_diff": {
            "added": added,
            "removed": removed,
            "modified": modified,
            "unchanged_count": unchanged_count,
            "total_left_tags": len(left_tags),
            "total_right_tags": len(right_tags),
        },
        "provenance_diff": {
            "c2pa_stripped": c2pa_stripped,
            "left_c2pa_status": left_profile["c2pa_status"],
            "right_c2pa_status": right_profile["c2pa_status"],
            "ai_tool_changed": left_profile["ai_tool"] != right_profile["ai_tool"],
            "editing_app_changed": left_profile["editing_app"] != right_profile["editing_app"],
        },
        "visual_diff": visual_diff,
        "audio_diff": audio_diff,
        "diff_summary_notes": notes,
    }
