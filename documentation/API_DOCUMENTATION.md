# REALITYCHECK AI — API Documentation

All endpoints are served under `/api/*` by FastAPI (port `8001`) and proxied cleanly on the public application port (`3000`). Workspace history, dashboard counts, artifacts, and reports resolve seamlessly to the local SQLite workspace (`usr_workspace`).

---

## Health & Dashboard Telemetry

### `GET /api/health`
Returns runtime health, FFmpeg readiness, SQLite database readiness, whether `GEMINI_API_KEY` is configured on the server, and per-model checkpoint load status (`efficientnet`, `manipulation_classifier`, `unet`, `audio_detector`).

### `GET /api/dashboard/summary?days=30`
- **Query Params**: `days` (`1..365`, default `30`).
- **Response**: Real SQLite counts computed across stored workspace investigations (`total_analyses`, `suspicious_media`, `no_strong_indicators`, `inconclusive_or_incomplete`, `avg_processing_time_ms`, `media_breakdown`, `daily_series`, `recent_investigations`, `key_insights`).

---

## Media Analysis Endpoints

### `POST /api/analyze/image`
- **Content-Type**: `multipart/form-data`
- **Fields**: `file` (`.jpg`, `.jpeg`, `.png`, `.webp`, max `20 MB`), `include_gemini` (`bool`, default `false`).
- **Response (`200 OK`)**: Structured image JSON with `analysis_id`, `file_information`, `ai_detection`, `manipulation_detection`, `forensic_analysis` (`ela`, `exif`, `noise_analysis`, `jpeg_analysis`), `explainability`, `overall_assessment`, `limitations`, and optional `gemini_explanation`.

### `POST /api/analyze/audio`
- **Content-Type**: `multipart/form-data`
- **Fields**: `file` (`.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, max `50 MB`), `segment_seconds` (`float`, optional), `include_gemini` (`bool`, default `false`).
- **Response (`200 OK`)**: Structured audio JSON with `analysis_id`, `audio_metadata`, `waveform_points` (`t`, `min`, `max`, `rms`), `spectral_features` (centroid, bandwidth, rolloff, flatness, flux, zero-crossing rate, 13-band `mfcc_summary`), `noise_analysis`, `segments`, `visualizations` (4 PNG artifact paths), `synthetic_audio_detection`, `overall_assessment`, `limitations`, and optional `gemini_explanation`.

### `POST /api/analyze/video`
- **Content-Type**: `multipart/form-data`
- **Fields**: `file` (`.mp4`, `.avi`, `.mov`, max `150 MB`), `sample_interval_seconds` (`0.1..60.0`, default `1.0`), `include_gemini` (`bool`, default `false`).
- **Response (`200 OK`)**: Async job descriptor (`job_id`, `status: "queued" | "processing"`, `frames_processed`, `total_frames`, `progress_percent`).

### `GET /api/jobs/{job_id}`
Polls background video processing status and returns the full persisted video investigation result in `result` once `status == "completed"`.

### `POST /api/analyze/frame`
- **Content-Type**: `multipart/form-data`
- **Fields**: `file` (JPEG/PNG live camera frame, max `20 MB`).
- **Response (`200 OK`)**: Real-time frame inference telemetry (`processing_time_ms`, `processed_resolution`, `ai_detection`, `manipulation_detection`, `overall_assessment`).

---

## Explanations, Results, Reports, History & Artifacts

### `GET /api/results/{analysis_id}`
Returns the persisted JSON investigation record (`report_available` flag attached) or `404` if not found.

### `POST /api/results/{analysis_id}/explain`
Invokes the server-side Gemini explainer (`gemini-4-hydrogen`) over the existing completed technical payload, updates the persisted SQLite record, and returns `{ analysis_id, gemini_explanation, result }`.

### `POST /api/reports/{analysis_id}`
Generates and stores a multi-section PDF investigation report on disk (`reports/{user_id}/{analysis_id}.pdf`) and marks `report_available: true` in SQLite.

### `GET /api/reports/{analysis_id}/download`
Streams the generated PDF file (`Content-Type: application/pdf`) after validating confinement within the workspace reports directory.

### `GET /api/history?media_type=&search=`
Lists stored investigations filtered optionally by `media_type` (`image`, `video`, `audio`) or filename/assessment `search` substring.

### `DELETE /api/history/{analysis_id}`
Deletes the SQLite investigation row and removes its associated artifact directory and generated PDF report from disk.

### `GET /api/artifacts/{analysis_id}/{artifact_path}`
Serves rendered artifact PNGs (Grad-CAM, ELA, Noise map, U-Net overlay, video thumbnails, audio waveform/spectrogram/Mel/MFCC plots) with strict path-traversal rejection.
