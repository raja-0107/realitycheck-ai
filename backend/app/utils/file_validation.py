"""Secure image file validation and safe filename utilities."""

from __future__ import annotations

import io
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.core.config import settings


class FileValidationError(ValueError):
    """Raised when an uploaded file fails extension, size, or decode checks."""


@dataclass(frozen=True)
class ValidatedImageInfo:
    """Metadata verified by actually decoding an uploaded image."""

    original_filename: str
    safe_filename: str
    extension: str
    image_format: str
    width: int
    height: int
    mode: str
    file_size_bytes: int


def sanitize_filename(filename: Optional[str], fallback: str = "upload") -> str:
    """Sanitize an untrusted filename while always preserving its extension."""
    if not filename:
        return fallback
    normalized = filename.replace("\\", "/")
    base = os.path.basename(normalized).strip()
    if not base:
        return fallback

    raw_stem, raw_ext = os.path.splitext(base)
    clean_ext = ""
    if raw_ext.startswith("."):
        ext_chars = re.sub(r"[^A-Za-z0-9.]", "", raw_ext)
        if ext_chars.startswith(".") and len(ext_chars) > 1:
            clean_ext = ext_chars[:16]

    clean_stem = re.sub(r"[^A-Za-z0-9._-]", "_", raw_stem).strip("._")
    if not clean_stem:
        fallback_stem = os.path.splitext(fallback)[0]
        clean_stem = re.sub(r"[^A-Za-z0-9._-]", "_", fallback_stem) or "upload"

    max_stem_len = max(1, 120 - len(clean_ext))
    return f"{clean_stem[:max_stem_len]}{clean_ext}" or fallback


def generate_safe_internal_filename(extension: str) -> str:
    """Generate a collision-free internal filename with a normalized extension."""
    ext = extension.lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    return f"{uuid.uuid4().hex}{ext}"


def validate_safe_subpath(base_dir: Path, target_path: Path) -> Path:
    """Ensure target_path resolves strictly inside base_dir to prevent traversal."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if resolved_base != resolved_target and resolved_base not in resolved_target.parents:
        raise FileValidationError("Invalid path: directory traversal is not permitted.")
    return resolved_target


def detect_image_magic_format(data: bytes) -> Optional[str]:
    """Identify image container format from leading magic bytes without trusting filename."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def validate_image_bytes(
    data: bytes,
    filename: Optional[str],
    max_size_bytes: Optional[int] = None,
) -> ValidatedImageInfo:
    """Validate image extension, magic signature, size, and actual pixel decoding."""
    if not data:
        raise FileValidationError("Uploaded image file is empty.")

    limit = max_size_bytes if max_size_bytes is not None else settings.max_image_size_bytes
    if len(data) > limit:
        max_mb = limit / (1024 * 1024)
        raise FileValidationError(f"Image exceeds maximum allowed size of {max_mb:.1f} MB.")

    safe_name = sanitize_filename(filename, fallback="image.jpg")
    ext = Path(safe_name).suffix.lower()
    if ext not in settings.allowed_image_extensions:
        raise FileValidationError(
            f"Unsupported image extension '{ext or 'none'}'. Allowed: {', '.join(settings.allowed_image_extensions)}."
        )

    magic_format = detect_image_magic_format(data)
    if magic_format is None or magic_format not in settings.allowed_image_formats:
        raise FileValidationError(
            "Invalid image file contents: file signature does not match JPEG, PNG, or WEBP."
        )

    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError(
            "Pillow (PIL) is required for full image decoding validation."
        ) from exc

    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

    try:
        with Image.open(io.BytesIO(data)) as img_check:
            img_check.verify()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            fmt = (img.format or "").upper()
            if fmt not in settings.allowed_image_formats:
                raise FileValidationError(f"Unsupported decoded image format: {fmt or 'unknown'}.")
            width, height = img.size
            mode = img.mode
    except FileValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise FileValidationError("Corrupted or unreadable image file.") from exc

    if width < settings.min_image_dimension or height < settings.min_image_dimension:
        raise FileValidationError(
            f"Image dimensions ({width}x{height}) are too small; minimum is "
            f"{settings.min_image_dimension}x{settings.min_image_dimension} pixels."
        )

    if width * height > settings.max_image_pixels:
        raise FileValidationError("Image pixel count exceeds safety limit.")

    return ValidatedImageInfo(
        original_filename=safe_name,
        safe_filename=generate_safe_internal_filename(ext),
        extension=ext,
        image_format=fmt,
        width=width,
        height=height,
        mode=mode,
        file_size_bytes=len(data),
    )
