"""Audio waveform, STFT spectrogram, Mel spectrogram, and MFCC visualization renderers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_clean_style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlabel(xlabel, fontsize=9, color="#475569")
    ax.set_ylabel(ylabel, fontsize=9, color="#475569")
    ax.tick_params(colors="#475569", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#CBD5E1")


def save_waveform_png(
    samples: np.ndarray,
    sample_rate: int,
    output_path: Path,
) -> str:
    """Render a clean time-domain amplitude waveform visualization."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Downsample gracefully for crisp plotting
    max_plot_samples = 12_000
    if samples.size > max_plot_samples:
        step = max(1, samples.size // max_plot_samples)
        plot_samples = samples[::step]
        times = np.linspace(0.0, samples.size / float(sample_rate), plot_samples.size)
    else:
        plot_samples = samples
        times = np.arange(samples.size, dtype=np.float32) / float(sample_rate)

    fig, ax = plt.subplots(figsize=(9.5, 2.8), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAF8FF")
    ax.plot(times, plot_samples, color="#6D28D9", linewidth=0.75, alpha=0.92)
    ax.axhline(0.0, color="#CBD5E1", linewidth=0.6)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(0.0, max(float(times[-1]) if times.size else 1.0, 0.1))
    ax.grid(True, linestyle="--", linewidth=0.4, color="#E2E8F0", alpha=0.8)
    _apply_clean_style(ax, "Audio Waveform (Normalized Amplitude)", "Time (s)", "Amplitude")
    fig.tight_layout()
    fig.savefig(output_path, format="png", dpi=140)
    plt.close(fig)
    return output_path.name


def save_spectrogram_png(
    stft_db: np.ndarray,
    times_sec: np.ndarray,
    freqs_hz: np.ndarray,
    output_path: Path,
) -> str:
    """Render STFT magnitude spectrogram in decibels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 3.2), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    t_max = float(times_sec[-1]) if times_sec.size else 1.0
    f_max = float(freqs_hz[-1]) if freqs_hz.size else 8000.0
    im = ax.imshow(
        stft_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(t_max, 0.1), 0.0, f_max],
        cmap="magma",
        vmin=-80.0,
        vmax=0.0,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Power (dB)", fontsize=8, color="#475569")
    cbar.ax.tick_params(labelsize=7, colors="#475569")
    _apply_clean_style(ax, "STFT Spectrogram", "Time (s)", "Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(output_path, format="png", dpi=140)
    plt.close(fig)
    return output_path.name


def save_mel_spectrogram_png(
    mel_db: np.ndarray,
    times_sec: np.ndarray,
    sample_rate: int,
    output_path: Path,
) -> str:
    """Render Mel-scaled spectrogram in decibels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 3.2), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    t_max = float(times_sec[-1]) if times_sec.size else 1.0
    im = ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(t_max, 0.1), 0.0, float(mel_db.shape[0])],
        cmap="plasma",
        vmin=-80.0,
        vmax=0.0,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Power (dB)", fontsize=8, color="#475569")
    cbar.ax.tick_params(labelsize=7, colors="#475569")
    _apply_clean_style(
        ax,
        f"Mel Spectrogram (0 – {sample_rate // 2} Hz)",
        "Time (s)",
        "Mel Band",
    )
    fig.tight_layout()
    fig.savefig(output_path, format="png", dpi=140)
    plt.close(fig)
    return output_path.name


def save_mfcc_png(
    mfcc: np.ndarray,
    times_sec: np.ndarray,
    output_path: Path,
) -> str:
    """Render MFCC coefficient heatmap over time."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 3.0), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    t_max = float(times_sec[-1]) if times_sec.size else 1.0
    # Exclude C0 energy bias from heatmap color scale so spectral envelope coefficients shine
    disp = mfcc[1:] if mfcc.shape[0] > 1 else mfcc
    vlim = max(float(np.percentile(np.abs(disp), 98)), 1.0)
    im = ax.imshow(
        disp,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(t_max, 0.1), 1.0, float(mfcc.shape[0])],
        cmap="PuOr",
        vmin=-vlim,
        vmax=vlim,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Coefficient", fontsize=8, color="#475569")
    cbar.ax.tick_params(labelsize=7, colors="#475569")
    _apply_clean_style(ax, "MFCC Feature Heatmap", "Time (s)", "MFCC Index")
    fig.tight_layout()
    fig.savefig(output_path, format="png", dpi=140)
    plt.close(fig)
    return output_path.name
