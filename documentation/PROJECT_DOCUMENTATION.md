# REALITYCHECK AI — Project Documentation

## Overview
**REALITYCHECK AI** is an AI-powered image, video, and audio authenticity verification workbench built with React, TypeScript, Vite, Tailwind CSS, Express, FastAPI, TensorFlow 2.x/Keras, OpenCV, FFmpeg, SciPy/Matplotlib, ReportLab, SQLite, and optional server-side Google Gemini explanations.

The system preserves honest reporting behavior across every pipeline:
- Pre-trained TensorFlow/Keras checkpoints (`EfficientNet-B0`, `Image Manipulation Classifier`, optional `U-Net`, optional `AudioSyntheticDetector`) are never replaced with random or synthetic predictions when weights are absent on disk (`status: "unavailable"`).
- Non-ML forensic modules (Error Level Analysis, EXIF inspection, Noise Residual variance, 8×8 JPEG blockiness, acoustic STFT/Mel/MFCC spectrograms, noise floor & SNR estimation, timestamped audio segmentation) run reliably on every uploaded asset.
- Server-side Google Gemini integration explains only the actual completed metrics produced by the local detectors and forensic modules without altering verdicts.

---

## Architecture & Directory Structure

- **`server.ts`** — Unified Node/Express server on port `3000`:
  - Spawns FastAPI (`uvicorn app.main:app --host 127.0.0.1 --port 8001`) automatically.
  - Proxies `/api/*` requests cleanly (including multipart media uploads and binary PNG/PDF downloads).
  - Mounts Vite middlewares in development and serves the compiled `dist/` bundle in production.
- **`backend/app/`** — FastAPI application (`create_app` in `main.py`):
  - `api/analysis_router.py`: Analysis, dashboard metrics, Gemini explanation trigger, history, PDF report generation/download, and path-confined artifact routes.
  - `image_analysis/`: Keras model loaders (`efficientnet_detector.py`, `manipulation_detector.py`, `unet_localizer.py`) and deterministic preprocessing.
  - `forensic/`: ELA (`ela.py`), EXIF metadata (`exif_inspector.py`), noise residual (`noise_analysis.py`), and JPEG blockiness (`jpeg_analysis.py`).
  - `explainability/`: TensorFlow gradient-weighted Grad-CAM (`gradcam.py`) and overlay rendering (`overlays.py`).
  - `video_analysis/`: FFmpeg/OpenCV decoding (`metadata.py`, `frame_extractor.py`), per-frame temporal tracking, and live camera frame analyzer (`realtime_analyzer.py`).
  - `audio_analysis/`: FFmpeg PCM decoding (`loader.py`, `metadata.py`), DSP & MFCC extraction + segmentation (`features.py`), waveform/STFT/Mel/MFCC Matplotlib plots (`visualizations.py`), optional Keras synthetic audio detector (`detector.py`), and orchestrator (`audio_pipeline.py`).
  - `services/`: Pipeline orchestrators (`image_pipeline.py`, `video_pipeline.py`), bounded background job worker (`job_manager.py`), model registry (`model_registry.py`), and Gemini explainer (`gemini_explainer.py`).
  - `database/`: SQLite schema & WAL repository (`db.py`, `repository.py`) with automatic local workspace (`usr_workspace`) resolution.
  - `reports/`: Multi-section ReportLab PDF generator (`pdf_generator.py`) for image, video, and audio investigations.
- **`src/`** — React + Vite + Lucide workstation UI (`App.tsx`, `layouts/MainLayout.tsx`, `pages/*`, `components/*`, `services/apiClient.ts`, `types/analysis.ts`).

---

## Environment Variables (`backend/.env` / `.env.example`)
| Variable | Default / Notes |
| --- | --- |
| `API_PORT` | `8001` (internal FastAPI port behind port `3000` Express proxy) |
| `GEMINI_API_KEY` | Backend-only Google Gemini API key (optional; never exposed to browser) |
| `GEMINI_MODEL` | `gemini-4-hydrogen` |
| `DATABASE_PATH` | `backend/data/realitycheck.db` |
| `TRAINED_MODELS_DIR` | `trained_models` |
| `ARTIFACTS_DIR` | `backend/data/artifacts` |
| `REPORTS_DIR` | `reports` |
| `TEMP_DIR` | `backend/tmp` |

---

## Running & Verifying
```bash
# Development (Express + Vite + FastAPI backend on port 3000)
npm run dev

# Typecheck & production build
npm run lint
npm run build

# Backend syntax check & full pytest suite (60 tests)
.venv/bin/python -m compileall -q backend/app backend/tests && .venv/bin/pytest -q backend/tests
```
