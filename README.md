# REALITYCHECK AI

**AI-Powered Image, Video, and Audio Authenticity Detection System**

REALITYCHECK AI combines TensorFlow 2.x/Keras neural network classifiers, classical digital & acoustic forensic modules, Grad-CAM explainability, optional server-side Google Gemini plain-English briefings, SQLite persistence, and downloadable ReportLab PDF investigation reports inside a unified React + FastAPI workbench.

---

## Key Capabilities

- **Image Authenticity & Forensics**: Supports `JPG`, `JPEG`, `PNG`, and `WEBP` (up to `20 MB`). Runs `EfficientNet-B0` AI detection and `Image Manipulation Classifier` (when trained weights are present), Error Level Analysis (ELA), EXIF metadata inspection, noise residual variance, 8×8 JPEG compression analysis, Grad-CAM attribution maps, and optional U-Net region localization.
- **Video Investigation & Frame Timeline**: Supports `MP4`, `AVI`, and `MOV` (up to `150 MB`) with configurable sampling intervals (`0.5s`–`5.0s`), bounded asynchronous background jobs, per-frame timeline filtering, and live webcam frame sampling (`Real-Time Analysis`).
- **Complete Audio Analysis**: Supports `MP3`, `WAV`, `M4A`, `FLAC`, and `OGG` (up to `50 MB`). Extracts container metadata, interactive waveform envelope, STFT spectrogram, Mel spectrogram, 13-band MFCC profile, noise floor & SNR estimates, timestamped segment transitions, and optional synthetic speech checks.
- **Server-Side Google Gemini Explainer**: Translates completed technical findings into a structured 8-section plain-English briefing without modifying or fabricating model verdicts (`GEMINI_API_KEY` remains strictly server-side).
- **PDF Investigation Reports & SQLite History**: Generates downloadable multi-section PDF reports with embedded visual evidence and persists investigation history in local SQLite (`WAL` mode).

---

## Architecture

- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4, Lucide React (`src/`).
- **Unified Runtime (`server.ts`)**: Express server on port `3000` that manages the FastAPI backend subprocess on internal port `8001`, streams `/api/*` uploads and binary PDF/PNG responses, mounts Vite in development, and serves `dist/` in production.
- **Backend (`backend/app/`)**: FastAPI, TensorFlow 2.x/Keras (`PyTorch` excluded), OpenCV, Pillow, FFmpeg, SciPy, Matplotlib, ReportLab, Google GenAI SDK, and SQLite (`backend/data/realitycheck.db`).

---

## Quick Start

```bash
# 1. Install frontend/server dependencies
npm install

# 2. Set up Python environment & install backend dependencies
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# 3. Configure environment variables (optional GEMINI_API_KEY in backend/.env)
cp backend/.env.example backend/.env

# 4. Run development server (Express + Vite + FastAPI on http://localhost:3000)
npm run dev
```

### Production Build & Start
```bash
npm run build
NODE_ENV=production npm start
```

### Verification & Tests
```bash
# Frontend TypeScript check
npm run lint

# Backend syntax check & full pytest suite (64 tests across Phases 1–12)
.venv/bin/python -m compileall -q backend/app backend/tests && .venv/bin/pytest -q backend/tests
```

---

## Documentation
- [Project Architecture & Operations](documentation/PROJECT_DOCUMENTATION.md)
- [REST API Reference](documentation/API_DOCUMENTATION.md)
- [ML Models & Weights Contract](documentation/MODEL_DOCUMENTATION.md)
- [Testing & Verification Report](documentation/TESTING_REPORT.md)
