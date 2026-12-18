"""Phase 4B: Safe EXIF Metadata Extraction and Forensic Inspection."""

from __future__ import annotations

import io
from typing import Any, Dict, List

from PIL import ExifTags, Image

SUSPICIOUS_OR_EDITING_SOFTWARE_HINTS = (
    "photoshop",
    "gimp",
    "lightroom",
    "affinity",
    "pixlr",
    "snapseed",
    "canva",
    "midjourney",
    "dall-e",
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "invokeai",
    "firefly",
)

# Restrict exposed extra tags to non-sensitive technical camera fields
SAFE_TECHNICAL_TAGS = {
    "Make",
    "Model",
    "Software",
    "DateTime",
    "DateTimeOriginal",
    "DateTimeDigitized",
    "Orientation",
    "XResolution",
    "YResolution",
    "ResolutionUnit",
    "ColorSpace",
    "ExifImageWidth",
    "ExifImageHeight",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "FocalLength",
    "LensMake",
    "LensModel",
}


def _sanitize_exif_value(value: Any) -> Any:
    """Convert Pillow EXIF objects (IFDRational, bytes, tuples) into JSON-safe values."""
    if isinstance(value, bytes):
        try:
            decoded = value.decode("utf-8", errors="replace").strip("\x00 ").strip()
            return decoded[:160] if decoded else f"<{len(value)} bytes>"
        except Exception:
            return f"<{len(value)} bytes>"
    if isinstance(value, (tuple, list)):
        return [_sanitize_exif_value(v) for v in value[:16]]
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        try:
            return round(float(value), 6) if value.denominator != 0 else str(value)
        except Exception:
            return str(value)
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return str(value)[:160]


def analyze_exif_metadata(image_bytes: bytes) -> Dict[str, Any]:
    """Extract non-sensitive EXIF metadata safely without treating missing EXIF as tampering."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            image_format = (img.format or "UNKNOWN").upper()
            raw_exif = img.getexif()
    except Exception as exc:
        return {
            "status": "failed",
            "exif_present": False,
            "error": f"Unable to inspect metadata ({type(exc).__name__}).",
            "caveats": [
                "Metadata inspection failed; this does not indicate manipulation."
            ],
        }

    extracted: Dict[str, Any] = {}
    gps_present = False
    malformed_tags = 0

    if raw_exif:
        for tag_id, raw_val in raw_exif.items():
            tag_name = str(ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}"))
            if tag_name == "GPSInfo":
                gps_present = True
                continue
            if tag_name not in SAFE_TECHNICAL_TAGS:
                continue
            try:
                extracted[tag_name] = _sanitize_exif_value(raw_val)
            except Exception:
                malformed_tags += 1

        # Also inspect nested ExifIFD (0x8769) where DateTimeOriginal & LensModel often live
        try:
            exif_ifd = raw_exif.get_ifd(0x8769)
            if exif_ifd:
                for sub_id, sub_val in exif_ifd.items():
                    sub_name = str(ExifTags.TAGS.get(sub_id, f"Tag_{sub_id}"))
                    if sub_name in SAFE_TECHNICAL_TAGS and sub_name not in extracted:
                        extracted[sub_name] = _sanitize_exif_value(sub_val)
        except Exception:
            malformed_tags += 1

    software_str = str(extracted.get("Software") or "").strip()
    matched_software_hints: List[str] = []
    if software_str:
        lowered = software_str.lower()
        for hint in SUSPICIOUS_OR_EDITING_SOFTWARE_HINTS:
            if hint in lowered:
                matched_software_hints.append(hint)

    exif_present = len(extracted) > 0 or gps_present
    caveats = [
        "Missing or stripped EXIF metadata is common on messaging apps and social platforms and is NOT proof of manipulation.",
    ]
    if gps_present:
        caveats.append(
            "GPS metadata was detected in the file and intentionally omitted from output for privacy."
        )
    if matched_software_hints:
        caveats.append(
            "Software metadata references an editing or generative tool; routine post-processing may explain this."
        )

    return {
        "status": "completed",
        "exif_present": exif_present,
        "image_format": image_format,
        "dimensions": {"width": width, "height": height},
        "camera_make": extracted.get("Make"),
        "camera_model": extracted.get("Model"),
        "software": extracted.get("Software"),
        "datetime": extracted.get("DateTimeOriginal") or extracted.get("DateTime"),
        "orientation": extracted.get("Orientation"),
        "gps_present": gps_present,
        "software_hints_detected": matched_software_hints,
        "malformed_tag_count": malformed_tags,
        "technical_fields": extracted,
        "caveats": caveats,
    }
