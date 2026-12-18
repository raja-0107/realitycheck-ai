"""FastAPI workspace API integration tests (direct dashboard, audio, image, video, Gemini, and reports)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app
from app.services.groq_explainer import GroqExplanationSchema
from app.services.model_registry import ModelRegistry


def _make_jpeg_bytes(seed: int = 12) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(160, 180, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_wav_bytes(duration_sec: float = 1.2, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False)
    sig = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_mp4_bytes(tmp_dir: Path) -> bytes:
    vid_path = tmp_dir / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.5:size=160x120:rate=8",
            "-pix_fmt",
            "yuv420p",
            str(vid_path),
        ],
        capture_output=True,
        check=True,
    )
    return vid_path.read_bytes()


def _mock_gemini_client_factory(_api_key: str, _timeout_ms: int) -> Any:
    payload = GroqExplanationSchema(
        what_was_detected="Automated forensic indicators and acoustic features were analyzed.",
        what_it_means="The system recorded signal statistics and checked model availability.",
        why_it_matters="Plain-English context helps reviewers interpret quantitative scores accurately.",
        confidence_explanation="ML classifier weights were unavailable in this test fixture.",
        important_evidence=["Signal noise and metadata metrics recorded faithfully."],
        overall_assessment="Matches the computed backend overall assessment label.",
        limitations=["Test fixture without trained checkpoint weights."],
        recommended_next_steps=["Inspect original file provenance if needed."],
    )

    class _Completions:
        def create(self, **_kwargs: Any) -> Any:
            class _Msg:
                content = payload.model_dump_json()

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    return _Client()


class TestPhase12WorkspaceAPI(unittest.TestCase):
    """Integration tests for login-free workspace FastAPI endpoints, SQLite persistence, and artifacts."""

    def _build_test_app(self, base: Path) -> TestClient:
        registry = ModelRegistry(
            efficientnet_dir=base / "models" / "eff",
            manipulation_dir=base / "models" / "manip",
            unet_dir=base / "models" / "unet",
            audio_dir=base / "models" / "audio",
        )
        registry.load_all()
        app = create_app(
            db_path=base / "data" / "test.db",
            registry=registry,
            reports_dir=base / "reports",
            artifacts_dir=base / "artifacts",
            temp_dir=base / "tmp",
            gemini_client_factory=_mock_gemini_client_factory,
        )
        return TestClient(app)

    def test_direct_dashboard_and_empty_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._build_test_app(Path(tmp))

            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            self.assertTrue(health.json()["database_ready"])

            dash = client.get("/api/dashboard/summary")
            self.assertEqual(dash.status_code, 200)
            self.assertEqual(dash.json()["total_analyses"], 0)
            self.assertEqual(client.get("/api/history").json(), [])

    def test_image_audio_gemini_reports_history_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            client = self._build_test_app(base)

            # Analyze an image
            img_res = client.post(
                "/api/analyze/image",
                files={"file": ("evidence.jpg", _make_jpeg_bytes(), "image/jpeg")},
            )
            self.assertEqual(img_res.status_code, 200)
            img_id = img_res.json()["analysis_id"]

            # Analyze an audio clip
            aud_res = client.post(
                "/api/analyze/audio",
                files={"file": ("voice_clip.wav", _make_wav_bytes(), "audio/wav")},
            )
            self.assertEqual(aud_res.status_code, 200)
            aud_json = aud_res.json()
            aud_id = aud_json["analysis_id"]
            self.assertEqual(aud_json["media_type"], "audio")
            self.assertEqual(aud_json["audio_metadata"]["audio_format"], "WAV")

            # Groq AI explanation generation on existing audio result
            with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_fake_key_for_mock"}):
                expl = client.post(f"/api/results/{aud_id}/explain")
            self.assertEqual(expl.status_code, 200)
            self.assertEqual(expl.json()["gemini_explanation"]["status"], "completed")

            # Generate and download audio PDF report
            rep_gen = client.post(f"/api/reports/{aud_id}")
            self.assertEqual(rep_gen.status_code, 200)
            rep_dl = client.get(rep_gen.json()["download_url"])
            self.assertEqual(rep_dl.status_code, 200)
            self.assertTrue(rep_dl.content.startswith(b"%PDF-"))

            # Artifact serving and path traversal rejection
            wf = client.get(f"/api/artifacts/{aud_id}/waveform.png")
            self.assertEqual(wf.status_code, 200)
            self.assertTrue(wf.content.startswith(b"\x89PNG"))

            trav = client.get(f"/api/artifacts/{aud_id}/..%2F..%2Ftest.db")
            self.assertIn(trav.status_code, (400, 404))

            # Dashboard summary & history reflect real 2 records
            dash = client.get("/api/dashboard/summary").json()
            self.assertEqual(dash["total_analyses"], 2)
            self.assertEqual(dash["media_breakdown"]["image"]["count"], 1)
            self.assertEqual(dash["media_breakdown"]["audio"]["count"], 1)

            hist_audio = client.get("/api/history?media_type=audio").json()
            self.assertEqual(len(hist_audio), 1)
            self.assertEqual(hist_audio[0]["id"], aud_id)
            self.assertTrue(hist_audio[0]["report_available"])

            # Retrieve image result cleanly
            self.assertEqual(client.get(f"/api/results/{img_id}").status_code, 200)

            # Delete audio record and confirm cleanup
            del_resp = client.delete(f"/api/history/{aud_id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertEqual(client.get(f"/api/results/{aud_id}").status_code, 404)
            self.assertEqual(client.get(f"/api/reports/{aud_id}/download").status_code, 404)

    def test_video_background_job_and_live_frame_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            client = self._build_test_app(base)

            live = client.post(
                "/api/analyze/frame",
                files={"file": ("cam.jpg", _make_jpeg_bytes(99), "image/jpeg")},
            )
            self.assertEqual(live.status_code, 200)
            self.assertEqual(live.json()["status"], "completed")

            mp4_bytes = _make_mp4_bytes(base)
            job_resp = client.post(
                "/api/analyze/video",
                data={"sample_interval_seconds": "1.0"},
                files={"file": ("test_clip.mp4", mp4_bytes, "video/mp4")},
            )
            self.assertEqual(job_resp.status_code, 200)
            job_id = job_resp.json()["job_id"]

            final_job: dict[str, Any] = {}
            deadline = time.time() + 15.0
            while time.time() < deadline:
                poll = client.get(f"/api/jobs/{job_id}")
                self.assertEqual(poll.status_code, 200)
                final_job = poll.json()
                if final_job["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.15)

            self.assertEqual(final_job.get("status"), "completed")
            self.assertIsNotNone(final_job.get("result"))
            self.assertEqual(final_job["result"]["media_type"], "video")

            remaining_tmp = list((base / "tmp").glob("*"))
            self.assertEqual(remaining_tmp, [])


if __name__ == "__main__":
    unittest.main()
