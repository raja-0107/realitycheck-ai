"""Audio DSP feature extraction: waveform envelope, STFT/Mel spectrograms, MFCCs, spectral/noise metrics, and timestamped segmentation."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.fft import dct
from scipy.signal import stft


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS.mmm."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{ms:03d}"


def _hz_to_mel(freq_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + freq_hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 64,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Build triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    high_freq = float(fmax if fmax is not None else sample_rate / 2.0)
    low_mel = _hz_to_mel(np.array([fmin], dtype=np.float64))[0]
    high_mel = _hz_to_mel(np.array([high_freq], dtype=np.float64))[0]
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_bins = np.floor((n_fft + 1) * hz_points / float(sample_rate)).astype(int)

    n_freq_bins = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_freq_bins), dtype=np.float32)

    for m in range(1, n_mels + 1):
        left = int(np.clip(fft_bins[m - 1], 0, n_freq_bins - 1))
        center = int(np.clip(fft_bins[m], 0, n_freq_bins - 1))
        right = int(np.clip(fft_bins[m + 1], 0, n_freq_bins - 1))
        if center == left:
            center = min(left + 1, n_freq_bins - 1)
        if right == center:
            right = min(center + 1, n_freq_bins - 1)

        for k in range(left, center):
            denom = max(center - left, 1)
            fbank[m - 1, k] = (k - left) / float(denom)
        for k in range(center, right):
            denom = max(right - center, 1)
            fbank[m - 1, k] = (right - k) / float(denom)

    # Slaney-style area normalization
    enorm = 2.0 / np.maximum(hz_points[2 : n_mels + 2] - hz_points[:n_mels], 1e-6)
    fbank *= enorm[:, np.newaxis].astype(np.float32)
    return fbank


def compute_waveform_points(
    samples: np.ndarray,
    sample_rate: int,
    num_points: int = 150,
) -> List[Dict[str, float]]:
    """Downsample waveform into min/max/rms envelope points for interactive charts."""
    total = int(samples.size)
    if total == 0:
        return []
    bins = min(num_points, total)
    edges = np.linspace(0, total, bins + 1, dtype=int)
    points: List[Dict[str, float]] = []
    for i in range(bins):
        s, e = int(edges[i]), int(edges[i + 1])
        chunk = samples[s:e] if e > s else samples[s : s + 1]
        points.append(
            {
                "t": round(((s + e) / 2.0) / float(sample_rate), 4),
                "min": round(float(np.min(chunk)), 5),
                "max": round(float(np.max(chunk)), 5),
                "rms": round(float(np.sqrt(np.mean(chunk**2))), 5),
            }
        )
    return points


def extract_spectral_and_mfcc(
    samples: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 64,
    n_mfcc: int = 13,
) -> Dict[str, Any]:
    """Compute STFT spectrogram, Mel spectrogram, MFCCs, and spectral descriptors."""
    # Pad short clips so at least 2 STFT frames are guaranteed
    min_len = max(n_fft, hop_length * 2)
    padded = samples
    if padded.size < min_len:
        padded = np.pad(padded, (0, min_len - padded.size), mode="constant")

    noverlap = n_fft - hop_length
    freqs, times, zxx = stft(
        padded,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )

    mag = np.abs(zxx).astype(np.float32)
    power = (mag**2).astype(np.float32)

    eps = 1e-10
    stft_db = (10.0 * np.log10(np.maximum(power, eps))).astype(np.float32)
    stft_db = stft_db - float(np.max(stft_db))

    mel_fb = build_mel_filterbank(sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_power = np.matmul(mel_fb, power)
    mel_db = (10.0 * np.log10(np.maximum(mel_power, eps))).astype(np.float32)
    mel_db = mel_db - float(np.max(mel_db))

    # Standard DCT-II MFCC on log Mel spectrum
    mfcc = dct(mel_db, type=2, axis=0, norm="ortho")[:n_mfcc, :].astype(np.float32)

    mfcc_summary = [
        {
            "coefficient": idx + 1,
            "mean": round(float(np.mean(mfcc[idx])), 4),
            "std": round(float(np.std(mfcc[idx])), 4),
        }
        for idx in range(mfcc.shape[0])
    ]

    # Per-frame spectral descriptors
    mag_sum = np.sum(mag, axis=0) + 1e-8
    freqs_col = freqs[:, np.newaxis]
    centroid = np.sum(freqs_col * mag, axis=0) / mag_sum
    bandwidth = np.sqrt(
        np.sum(((freqs_col - centroid[np.newaxis, :]) ** 2) * mag, axis=0) / mag_sum
    )

    # Spectral rolloff (85% of spectral energy)
    power_sum = np.sum(power, axis=0) + 1e-12
    cum_energy = np.cumsum(power, axis=0)
    thresholds = 0.85 * power_sum[np.newaxis, :]
    rolloff_idx = np.argmax(cum_energy >= thresholds, axis=0)
    rolloff = freqs[rolloff_idx]

    # Spectral flatness (geometric mean / arithmetic mean of power spectrum)
    geo_mean = np.exp(np.mean(np.log(np.maximum(power, eps)), axis=0))
    arith_mean = np.mean(np.maximum(power, eps), axis=0)
    flatness = np.clip(geo_mean / np.maximum(arith_mean, eps), 0.0, 1.0)

    # Spectral flux across adjacent frames
    if mag.shape[1] > 1:
        norm_mag = mag / np.maximum(mag_sum[np.newaxis, :], 1e-8)
        flux = np.sqrt(np.sum(np.diff(norm_mag, axis=1) ** 2, axis=0))
        flux_full = np.concatenate([np.array([0.0], dtype=np.float32), flux])
    else:
        flux_full = np.zeros(mag.shape[1], dtype=np.float32)

    # Frame-aligned zero crossing rate
    frame_len = n_fft
    zcr_vals: List[float] = []
    for t_sec in times:
        center_sample = int(t_sec * sample_rate)
        start = max(0, center_sample - frame_len // 2)
        end = min(padded.size, start + frame_len)
        seg = padded[start:end]
        if seg.size > 1:
            crossings = np.sum(np.abs(np.diff(np.signbit(seg).astype(np.int8))))
            zcr_vals.append(float(crossings / float(seg.size - 1)))
        else:
            zcr_vals.append(0.0)
    zcr_arr = np.asarray(zcr_vals, dtype=np.float32)

    spectral_summary: Dict[str, Any] = {
        "n_fft": n_fft,
        "hop_length": hop_length,
        "n_mels": n_mels,
        "n_mfcc": n_mfcc,
        "spectral_centroid_hz": {
            "mean": round(float(np.mean(centroid)), 2),
            "std": round(float(np.std(centroid)), 2),
        },
        "spectral_bandwidth_hz": {
            "mean": round(float(np.mean(bandwidth)), 2),
            "std": round(float(np.std(bandwidth)), 2),
        },
        "spectral_rolloff_hz": {
            "mean": round(float(np.mean(rolloff)), 2),
            "std": round(float(np.std(rolloff)), 2),
        },
        "spectral_flatness": {
            "mean": round(float(np.mean(flatness)), 5),
            "std": round(float(np.std(flatness)), 5),
        },
        "spectral_flux": {
            "mean": round(float(np.mean(flux_full)), 5),
            "max": round(float(np.max(flux_full)), 5),
        },
        "zero_crossing_rate": {
            "mean": round(float(np.mean(zcr_arr)), 5),
            "std": round(float(np.std(zcr_arr)), 5),
        },
        "mfcc_summary": mfcc_summary,
    }

    return {
        "summary": spectral_summary,
        "arrays": {
            "freqs": freqs,
            "times": times,
            "stft_db": stft_db,
            "mel_db": mel_db,
            "mfcc": mfcc,
            "centroid": centroid,
            "flatness": flatness,
            "flux": flux_full,
            "zcr": zcr_arr,
        },
    }


def compute_mel_model_tensor(
    samples: np.ndarray,
    sample_rate: int,
    target_shape: Tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Compute a normalized Mel-spectrogram tensor (1, H, W, 1) for Keras audio inference."""
    from PIL import Image

    res = extract_spectral_and_mfcc(
        samples, sample_rate=sample_rate, n_fft=1024, hop_length=256, n_mels=target_shape[0]
    )
    mel_db = res["arrays"]["mel_db"]
    # Scale [-80, 0] dB -> [0, 1]
    norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)
    # Resize cleanly to (target_h, target_w)
    pil_img = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L")
    resized = pil_img.resize((target_shape[1], target_shape[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr[np.newaxis, ..., np.newaxis]


def compute_mel_and_mfcc_tensors(
    samples: np.ndarray,
    sample_rate: int,
    mel_shape: Tuple[int, int] = (128, 128),
    mfcc_shape: Tuple[int, int] = (40, 128),
    n_fft: int = 1024,
    hop_length: int = 256,
    duration_seconds: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute batched (N, H_mel, W_mel, 1) Mel and (N, H_mfcc, W_mfcc, 1) MFCC tensors.

    Slices/pads waveform into fixed-duration windows matching Librosa Colab preprocessing
    (htk=True, Slaney Mel filterbank, top_db=80, DCT-II ortho MFCC, z-score scaled to [0, 1]).
    """
    from PIL import Image

    win_samples = max(n_fft, int(round(duration_seconds * float(sample_rate))))
    wav = np.asarray(samples, dtype=np.float32).reshape(-1)

    windows: List[np.ndarray] = []
    if wav.size <= win_samples:
        padded = np.zeros(win_samples, dtype=np.float32)
        if wav.size > 0:
            padded[: wav.size] = wav
        windows.append(padded)
    else:
        max_windows = 4
        starts = np.linspace(0, wav.size - win_samples, num=min(max_windows, max(1, wav.size // win_samples + 1)), dtype=int)
        for s in starts:
            windows.append(wav[s : s + win_samples])

    mel_batch: List[np.ndarray] = []
    mfcc_batch: List[np.ndarray] = []

    for chunk in windows:
        res = extract_spectral_and_mfcc(
            chunk,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=mel_shape[0],
            n_mfcc=mfcc_shape[0],
        )
        mel_db = res["arrays"]["mel_db"]
        mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)
        mel_pil = Image.fromarray((mel_norm * 255.0).astype(np.uint8), mode="L")
        mel_resized = mel_pil.resize((mel_shape[1], mel_shape[0]), Image.Resampling.BILINEAR)
        mel_arr = (np.asarray(mel_resized, dtype=np.float32) / 255.0)[..., np.newaxis]
        mel_batch.append(mel_arr)

        mfcc_raw = res["arrays"]["mfcc"]
        mfcc_mean = float(np.mean(mfcc_raw))
        mfcc_std = float(np.std(mfcc_raw)) + 1e-6
        mfcc_z = np.clip((mfcc_raw - mfcc_mean) / mfcc_std, -3.0, 3.0)
        mfcc_norm = (mfcc_z + 3.0) / 6.0
        mfcc_pil = Image.fromarray((mfcc_norm * 255.0).astype(np.uint8), mode="L")
        mfcc_resized = mfcc_pil.resize((mfcc_shape[1], mfcc_shape[0]), Image.Resampling.BILINEAR)
        mfcc_arr = (np.asarray(mfcc_resized, dtype=np.float32) / 255.0)[..., np.newaxis]
        mfcc_batch.append(mfcc_arr)

    return np.stack(mel_batch, axis=0).astype(np.float32), np.stack(mfcc_batch, axis=0).astype(np.float32)


def analyze_audio_noise(samples: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """Perform acoustic noise floor, SNR, silence, clipping, and dynamic-range analysis."""
    eps = 1e-10
    rms_global = float(np.sqrt(np.mean(samples**2)))
    peak_global = float(np.max(np.abs(samples)))
    rms_dbfs = 20.0 * np.log10(max(rms_global, eps))
    peak_dbfs = 20.0 * np.log10(max(peak_global, eps))
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs)

    clipping_ratio = float(np.mean(np.abs(samples) >= 0.99))

    # 25ms short-window RMS frame energy
    win = max(64, int(0.025 * sample_rate))
    hop = max(32, win // 2)
    frame_rms_db: List[float] = []
    for start in range(0, max(1, samples.size - win + 1), hop):
        chunk = samples[start : start + win]
        r = float(np.sqrt(np.mean(chunk**2)))
        frame_rms_db.append(float(20.0 * np.log10(max(r, eps))))

    if not frame_rms_db:
        frame_rms_db = [float(rms_dbfs)]

    frame_arr = np.asarray(frame_rms_db, dtype=np.float32)
    noise_floor_dbfs = float(np.percentile(frame_arr, 10))
    active_level_dbfs = float(np.percentile(frame_arr, 90))
    snr_estimate_db = max(0.0, active_level_dbfs - noise_floor_dbfs)
    dynamic_range_db = float(np.max(frame_arr) - np.min(frame_arr))
    silence_ratio = float(np.mean(frame_arr < -50.0))

    caveats = [
        "Noise floor, SNR, and silence measurements are acoustic indicators and do not independently prove synthetic speech or audio splicing.",
        "Studio voiceovers, noise-suppression filters, and heavy MP3 compression naturally lower noise floors and alter high-frequency rolloff.",
    ]

    indicator_level = "low"
    if clipping_ratio >= 0.01 or (snr_estimate_db < 8.0 and silence_ratio < 0.90):
        indicator_level = "elevated"
    elif (noise_floor_dbfs <= -78.0 and silence_ratio >= 0.15) or snr_estimate_db >= 55.0:
        indicator_level = "moderate"
    elif silence_ratio >= 0.95:
        indicator_level = "moderate"
        caveats.append("Recording consists almost entirely of near-silence.")

    return {
        "status": "completed",
        "rms_energy_dbfs": round(float(rms_dbfs), 2),
        "peak_amplitude_dbfs": round(float(peak_dbfs), 2),
        "crest_factor_db": round(float(crest_factor_db), 2),
        "noise_floor_dbfs": round(noise_floor_dbfs, 2),
        "active_signal_dbfs": round(active_level_dbfs, 2),
        "snr_estimate_db": round(snr_estimate_db, 2),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "silence_ratio": round(silence_ratio, 4),
        "clipping_ratio": round(clipping_ratio, 6),
        "indicator_level": indicator_level,
        "caveats": caveats,
    }


def segment_audio_timeline(
    samples: np.ndarray,
    sample_rate: int,
    spectral_arrays: Dict[str, np.ndarray],
    segment_seconds: float = 2.0,
) -> List[Dict[str, Any]]:
    """Slice audio into timestamped segments and detect cross-segment acoustic transitions."""
    total_dur = samples.size / float(sample_rate)
    seg_len_sec = max(0.5, float(segment_seconds))
    if total_dur < seg_len_sec:
        seg_len_sec = max(0.1, total_dur)

    times = spectral_arrays["times"]
    centroid = spectral_arrays["centroid"]
    flatness = spectral_arrays["flatness"]
    flux = spectral_arrays["flux"]
    zcr = spectral_arrays["zcr"]

    raw_segments: List[Dict[str, Any]] = []
    seg_samples = max(1, int(round(seg_len_sec * sample_rate)))
    idx = 0
    start_sample = 0
    eps = 1e-10

    while start_sample < samples.size:
        end_sample = min(samples.size, start_sample + seg_samples)
        # Merge tiny trailing sliver (<0.25s) into previous segment if one already exists
        if raw_segments and (end_sample - start_sample) < int(0.25 * sample_rate):
            prev = raw_segments[-1]
            prev_chunk = samples[int(round(prev["start_seconds"] * sample_rate)) : end_sample]
            prev["end_seconds"] = round(end_sample / float(sample_rate), 3)
            prev["end_formatted"] = format_timestamp(end_sample / float(sample_rate))
            prev["duration_seconds"] = round(prev["end_seconds"] - prev["start_seconds"], 3)
            rms = float(np.sqrt(np.mean(prev_chunk**2)))
            prev["rms_dbfs"] = round(float(20.0 * np.log10(max(rms, eps))), 2)
            prev["peak_amplitude"] = round(float(np.max(np.abs(prev_chunk))), 4)
            break

        idx += 1
        chunk = samples[start_sample:end_sample]
        start_sec = start_sample / float(sample_rate)
        end_sec = end_sample / float(sample_rate)
        rms = float(np.sqrt(np.mean(chunk**2)))
        rms_db = float(20.0 * np.log10(max(rms, eps)))
        peak = float(np.max(np.abs(chunk)))

        mask = (times >= start_sec) & (times <= end_sec)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(times - ((start_sec + end_sec) / 2.0))))
            seg_centroid = float(centroid[nearest])
            seg_flatness = float(flatness[nearest])
            seg_flux = float(flux[nearest])
            seg_zcr = float(zcr[nearest])
        else:
            seg_centroid = float(np.mean(centroid[mask]))
            seg_flatness = float(np.mean(flatness[mask]))
            seg_flux = float(np.max(flux[mask]))
            seg_zcr = float(np.mean(zcr[mask]))

        raw_segments.append(
            {
                "segment_index": idx,
                "start_seconds": round(start_sec, 3),
                "end_seconds": round(end_sec, 3),
                "start_formatted": format_timestamp(start_sec),
                "end_formatted": format_timestamp(end_sec),
                "duration_seconds": round(end_sec - start_sec, 3),
                "rms_dbfs": round(rms_db, 2),
                "peak_amplitude": round(peak, 4),
                "spectral_centroid_hz": round(seg_centroid, 2),
                "spectral_flatness": round(seg_flatness, 5),
                "spectral_flux": round(seg_flux, 5),
                "zero_crossing_rate": round(seg_zcr, 5),
                "indicator": "nominal",
                "note": "Acoustic profile within normal range of recording.",
            }
        )
        start_sample = end_sample

    # Evaluate cross-segment discontinuities & anomalies
    if raw_segments:
        flux_vals = np.array([s["spectral_flux"] for s in raw_segments], dtype=np.float32)
        flux_med = float(np.median(flux_vals))
        flux_std = float(np.std(flux_vals))
        rms_vals = np.array([s["rms_dbfs"] for s in raw_segments], dtype=np.float32)
        rms_med = float(np.median(rms_vals))

        for seg in raw_segments:
            notes: List[str] = []
            if seg["rms_dbfs"] < -55.0:
                seg["indicator"] = "silent"
                notes.append("Near-silent interval (RMS < -55 dBFS)")
            else:
                if seg["peak_amplitude"] >= 0.99:
                    notes.append("Peak amplitude near digital clipping")
                if flux_std > 1e-4 and seg["spectral_flux"] > flux_med + 2.5 * flux_std:
                    notes.append("Elevated spectral flux transition")
                if abs(seg["rms_dbfs"] - rms_med) >= 18.0 and seg["rms_dbfs"] > -55.0:
                    notes.append("Sharp energy shift relative to recording median")

                if notes:
                    seg["indicator"] = "elevated"
                else:
                    seg["indicator"] = "nominal"
                    notes.append("Consistent with surrounding segments")
            seg["note"] = "; ".join(notes) + "."

    return raw_segments
