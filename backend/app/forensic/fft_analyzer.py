"""2D FFT Frequency-Domain Spectrum & Upsampling Grid Artifact Analyzer."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np


def run_fft_frequency_analysis(rgb_image: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute centered 2D FFT log-magnitude spectrum and radial frequency indicators.

    Detects periodic high-frequency grid peaks (common in GAN/diffusion upsamplers)
    and steep high-frequency spectral roll-off without altering ML classification scores.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {rgb_image.shape}.")

    gray = cv2.cvtColor(rgb_image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape

    # Apply Hann window to suppress boundary wrap-around cross artifacts in 2D FFT
    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    window = np.outer(win_y, win_x)
    centered_spatial = (gray - float(np.mean(gray))) * window

    f_shift = np.fft.fftshift(np.fft.fft2(centered_spatial))
    magnitude = np.log1p(np.abs(f_shift))

    # Build radial distance map normalized to [0, 1] at Nyquist corner
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = max(float(min(cy, cx)), 1.0)
    norm_r = dist / max_radius

    # Radial azimuthal average (32 bins across [0, 1])
    num_bins = 32
    radial_profile = []
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    for idx in range(num_bins):
        mask = (norm_r >= edges[idx]) & (norm_r < edges[idx + 1])
        if np.any(mask):
            radial_profile.append(round(float(np.mean(magnitude[mask])), 4))
        else:
            radial_profile.append(0.0)

    low_mask = (norm_r >= 0.03) & (norm_r < 0.25)
    mid_mask = (norm_r >= 0.25) & (norm_r < 0.60)
    high_mask = (norm_r >= 0.60) & (norm_r <= 1.0)

    low_energy = float(np.mean(magnitude[low_mask])) if np.any(low_mask) else 0.0
    mid_energy = float(np.mean(magnitude[mid_mask])) if np.any(mid_mask) else 0.0
    high_energy = float(np.mean(magnitude[high_mask])) if np.any(high_mask) else 0.0

    # Measure high-frequency peak prominence relative to median mid/high annulus
    outer_annulus = (norm_r >= 0.30) & (norm_r <= 0.98)
    if np.any(outer_annulus):
        outer_vals = magnitude[outer_annulus]
        outer_med = float(np.median(outer_vals))
        outer_std = float(np.std(outer_vals))
        peak_threshold = outer_med + 3.5 * max(outer_std, 1e-4)
        peak_ratio = float(np.mean(outer_vals > peak_threshold))
        # Also detect discrete bright grid spikes (p99.9 / median)
        p999 = float(np.percentile(outer_vals, 99.9))
        spectral_spike_ratio = round(p999 / max(outer_med, 1e-4), 4)
    else:
        peak_ratio = 0.0
        spectral_spike_ratio = 1.0

    high_to_low_ratio = round(high_energy / max(low_energy, 1e-4), 4)

    # Colorized spectrum visualization (fixed 360x360 or proportional display map)
    spec_min = float(np.min(magnitude))
    spec_max = float(np.max(magnitude))
    denom = max(spec_max - spec_min, 1e-5)
    spec_norm = np.clip(((magnitude - spec_min) / denom) * 255.0, 0.0, 255.0).astype(np.uint8)
    spec_bgr = cv2.applyColorMap(spec_norm, cv2.COLORMAP_INFERNO)
    fft_rgb = cv2.cvtColor(spec_bgr, cv2.COLOR_BGR2RGB)

    indicator_level = "low"
    if spectral_spike_ratio >= 2.15 or peak_ratio >= 0.012:
        indicator_level = "elevated"
    elif spectral_spike_ratio >= 1.75 or peak_ratio >= 0.006:
        indicator_level = "moderate"

    summary: Dict[str, Any] = {
        "status": "completed",
        "method": "Windowed 2D FFT Log-Magnitude Spectrum & Azimuthal Radial Profile",
        "low_freq_mean": round(low_energy, 4),
        "mid_freq_mean": round(mid_energy, 4),
        "high_freq_mean": round(high_energy, 4),
        "high_to_low_ratio": high_to_low_ratio,
        "spectral_spike_ratio": spectral_spike_ratio,
        "periodic_peak_ratio": round(peak_ratio, 6),
        "radial_profile": radial_profile,
        "indicator_level": indicator_level,
        "caveats": [
            "Periodic FFT peaks can indicate neural upsampling grids, halftone print screens, or aggressive sharpening filters.",
            "Aggressive JPEG downscaling can suppress high-frequency synthetic artifacts.",
        ],
    }
    return summary, fft_rgb
