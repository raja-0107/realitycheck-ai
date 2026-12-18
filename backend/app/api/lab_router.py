"""FastAPI routes for Side-by-Side Media Diff Lab."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)

from app.auth.dependencies import AuthenticatedUser, get_current_user
from app.core.config import settings
from app.lab.media_diff import compare_media_files
from app.utils.file_validation import sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/lab", tags=["Media Diff Lab"])


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{label} exceeds maximum allowed size of {max_mb:.1f} MB.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} is empty.",
        )
    return data


@router.post("/compare")
async def compare_media_endpoint(
    left_file: UploadFile = File(...),
    right_file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> Dict[str, Any]:
    """Compare two uploaded media files side-by-side (hashes, metadata, C2PA, pixel/ELA/audio diff)."""
    _ = current_user
    max_compare_bytes = max(settings.max_image_size_bytes, settings.max_audio_size_bytes)
    left_bytes = await _read_upload_bounded(left_file, max_compare_bytes, "Left file")
    right_bytes = await _read_upload_bounded(right_file, max_compare_bytes, "Right file")

    left_name = sanitize_filename(left_file.filename, fallback="left.jpg")
    right_name = sanitize_filename(right_file.filename, fallback="right.jpg")

    try:
        return compare_media_files(
            left_bytes=left_bytes,
            left_filename=left_name,
            right_bytes=right_bytes,
            right_filename=right_name,
            include_visual_diff=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Side-by-side media diff failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Side-by-side comparison failed ({type(exc).__name__}).",
        ) from exc
