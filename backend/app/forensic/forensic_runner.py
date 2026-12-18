"""Phase 4 forensic coordinator running ELA, EXIF, Noise, and JPEG compression analyses."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from app.forensic.copy_move_detector import run_copy_move_analysis
from app.forensic.double_compression import run_double_compression_analysis
from app.forensic.ela import run_error_level_analysis
from app.forensic.exif_analyzer import analyze_exif_metadata
from app.forensic.fft_analyzer import run_fft_frequency_analysis
from app.forensic.jpeg_analyzer import analyze_jpeg_compression
from app.forensic.noise_analyzer import run_noise_analysis
from app.image_analysis.preprocessing import load_rgb_image_from_bytes

logger = logging.getLogger(__name__)


def _save_rgb_png(rgb_array: np.ndarray, destination: Path) -> str:
    """Save an uint8 RGB array as PNG and return the filename."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_array.astype(np.uint8), mode="RGB").save(
        destination, format="PNG"
    )
    return destination.name


def run_all_forensics(
    image_bytes: bytes,
    rgb_image: Optional[np.ndarray] = None,
    output_dir: Optional[Path] = None,
    include_jpeg_analysis: bool = True,
) -> Dict[str, Any]:
    """Execute digital forensic analyses (ELA, EXIF, Noise, JPEG, FFT, Ghost, Copy-Move) and save visual maps."""
    if rgb_image is None:
        rgb_image = load_rgb_image_from_bytes(image_bytes)

    ela_map: Optional[np.ndarray] = None
    noise_map: Optional[np.ndarray] = None
    fft_map: Optional[np.ndarray] = None
    ghost_map: Optional[np.ndarray] = None
    copy_move_map: Optional[np.ndarray] = None
    saved_files: Dict[str, Optional[str]] = {
        "ela_map": None,
        "noise_map": None,
        "fft_map": None,
        "jpeg_ghost_map": None,
        "copy_move_map": None,
    }

    try:
        ela_summary, ela_map = run_error_level_analysis(image_bytes)
        if output_dir is not None and ela_map is not None:
            saved_files["ela_map"] = _save_rgb_png(ela_map, output_dir / "ela_map.png")
    except Exception as exc:
        logger.exception("ELA failed")
        ela_summary = {
            "status": "failed",
            "error": f"ELA processing error ({type(exc).__name__}).",
        }

    try:
        exif_summary = analyze_exif_metadata(image_bytes)
    except Exception as exc:
        logger.exception("EXIF extraction failed")
        exif_summary = {
            "status": "failed",
            "exif_present": False,
            "error": f"EXIF extraction error ({type(exc).__name__}).",
        }

    try:
        noise_summary, noise_map = run_noise_analysis(rgb_image)
        if output_dir is not None and noise_map is not None:
            saved_files["noise_map"] = _save_rgb_png(
                noise_map, output_dir / "noise_map.png"
            )
    except Exception as exc:
        logger.exception("Noise analysis failed")
        noise_summary = {
            "status": "failed",
            "error": f"Noise analysis error ({type(exc).__name__}).",
        }

    try:
        fft_summary, fft_map = run_fft_frequency_analysis(rgb_image)
        if output_dir is not None and fft_map is not None:
            saved_files["fft_map"] = _save_rgb_png(
                fft_map, output_dir / "fft_spectrum_map.png"
            )
    except Exception as exc:
        logger.exception("2D FFT spectrum analysis failed")
        fft_summary = {
            "status": "failed",
            "error": f"FFT analysis error ({type(exc).__name__}).",
        }

    if include_jpeg_analysis:
        try:
            jpeg_summary = analyze_jpeg_compression(image_bytes)
        except Exception as exc:
            logger.exception("JPEG compression analysis failed")
            jpeg_summary = {
                "status": "failed",
                "error": f"JPEG analysis error ({type(exc).__name__}).",
            }

        try:
            double_comp_summary, ghost_map = run_double_compression_analysis(image_bytes)
            if output_dir is not None and ghost_map is not None:
                saved_files["jpeg_ghost_map"] = _save_rgb_png(
                    ghost_map, output_dir / "jpeg_ghost_map.png"
                )
        except Exception as exc:
            logger.exception("Double compression ghost analysis failed")
            double_comp_summary = {
                "status": "failed",
                "error": f"Double compression analysis error ({type(exc).__name__}).",
            }

        try:
            copy_move_summary, copy_move_map = run_copy_move_analysis(rgb_image)
            if output_dir is not None and copy_move_map is not None:
                saved_files["copy_move_map"] = _save_rgb_png(
                    copy_move_map, output_dir / "copy_move_map.png"
                )
        except Exception as exc:
            logger.exception("Copy-move detection failed")
            copy_move_summary = {
                "status": "failed",
                "error": f"Copy-move analysis error ({type(exc).__name__}).",
            }
    else:
        jpeg_summary = {
            "status": "skipped",
            "reason": "Skipped for lightweight frame scan.",
        }
        double_comp_summary = {
            "status": "skipped",
            "reason": "Skipped for lightweight frame scan.",
        }
        copy_move_summary = {
            "status": "skipped",
            "reason": "Skipped for lightweight frame scan.",
        }

    return {
        "forensic_analysis": {
            "ela": ela_summary,
            "exif": exif_summary,
            "noise_analysis": noise_summary,
            "jpeg_analysis": jpeg_summary,
            "fft_analysis": fft_summary,
            "double_compression": double_comp_summary,
            "copy_move": copy_move_summary,
        },
        "visualizations": {
            "ela_map": ela_map,
            "noise_map": noise_map,
            "fft_map": fft_map,
            "jpeg_ghost_map": ghost_map,
            "copy_move_map": copy_move_map,
        },
        "saved_files": saved_files,
    }
