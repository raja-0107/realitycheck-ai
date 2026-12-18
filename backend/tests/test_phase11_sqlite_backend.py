"""Phase 11 tests: FastAPI Backend & SQLite database persistence, durability, validation, and cleanup."""

from __future__ import annotations

import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.db import get_connection, init_db
from app.database.repository import (
    DEFAULT_WORKSPACE_USER_ID,
    create_job,
    ensure_default_workspace_user,
    get_job,
    save_analysis,
)
from app.main import create_app
from app.services.model_registry import ModelRegistry


def _make_jpeg_bytes(seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(96, 96, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class TestPhase11SQLiteBackend(unittest.TestCase):
    """Verify SQLite schema, WAL mode, cross-restart persistence, query escaping, and validation."""

    def _build_client(self, base: Path) -> TestClient:
        registry = ModelRegistry(
            efficientnet_dir=base / "models" / "eff",
            manipulation_dir=base / "models" / "manip",
            unet_dir=base / "models" / "unet",
            audio_dir=base / "models" / "audio",
        )
        registry.load_all()
        app = create_app(
            db_path=base / "data" / "phase11.db",
            registry=registry,
            reports_dir=base / "reports",
            artifacts_dir=base / "artifacts",
            temp_dir=base / "tmp",
        )
        return TestClient(app)

    def test_sqlite_schema_wal_and_foreign_keys_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = init_db(Path(tmp) / "schema.db")
            with get_connection(db_path) as conn:
                fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
                jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                tables = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            self.assertEqual(fk, 1)
            self.assertEqual(str(jm).lower(), "wal")
            self.assertTrue({"users", "analyses", "jobs", "revoked_tokens"}.issubset(tables))

    def test_sqlite_persistence_survives_app_restart_and_escapes_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # Instance 1 writes 2 images + generates a PDF report
            c1 = self._build_client(base)
            r_a = c1.post(
                "/api/analyze/image",
                files={"file": ("evidence_alpha.jpg", _make_jpeg_bytes(1), "image/jpeg")},
            )
            r_b = c1.post(
                "/api/analyze/image",
                files={"file": ("evidenceXalpha.jpg", _make_jpeg_bytes(2), "image/jpeg")},
            )
            self.assertEqual(r_a.status_code, 200)
            self.assertEqual(r_b.status_code, 200)
            id_a = r_a.json()["analysis_id"]

            rep = c1.post(f"/api/reports/{id_a}")
            self.assertEqual(rep.status_code, 200)

            # Brand-new FastAPI app instance pointing at the same SQLite DB
            c2 = self._build_client(base)
            dash = c2.get("/api/dashboard/summary").json()
            self.assertEqual(dash["total_analyses"], 2)

            # Underscore search must NOT act as single-char SQL wildcard
            lit = c2.get("/api/history?search=evidence_alpha").json()
            self.assertEqual(len(lit), 1)
            self.assertEqual(lit[0]["id"], id_a)

            # Verify stored result & PDF report survived restart
            fetched = c2.get(f"/api/results/{id_a}").json()
            self.assertEqual(fetched["analysis_id"], id_a)
            self.assertTrue(fetched["report_available"])
            dl = c2.get(f"/api/reports/{id_a}/download")
            self.assertEqual(dl.status_code, 200)
            self.assertTrue(dl.content.startswith(b"%PDF-"))

            # Delete must purge SQLite row, artifacts dir, and report file on disk
            art_dir = base / "artifacts" / DEFAULT_WORKSPACE_USER_ID / id_a
            pdf_file = base / "reports" / DEFAULT_WORKSPACE_USER_ID / f"{id_a}.pdf"
            self.assertTrue(art_dir.exists())
            self.assertTrue(pdf_file.exists())

            del_res = c2.delete(f"/api/history/{id_a}")
            self.assertEqual(del_res.status_code, 200)
            self.assertFalse(art_dir.exists())
            self.assertFalse(pdf_file.exists())

    def test_stale_inflight_jobs_recovered_on_startup_and_save_preserves_report_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            db_path = init_db(base / "data" / "phase11.db")
            ensure_default_workspace_user(db_path)

            create_job(
                job_id="job_orphan_123",
                analysis_id="ana_orphan_123",
                user_id=DEFAULT_WORKSPACE_USER_ID,
                total_frames=5,
                db_path=db_path,
            )

            # Starting FastAPI should mark orphaned queued jobs as failed cleanly
            _ = self._build_client(base)
            job = get_job("job_orphan_123", DEFAULT_WORKSPACE_USER_ID, db_path=db_path)
            self.assertIsNotNone(job)
            assert job is not None
            self.assertEqual(job["status"], "failed")
            self.assertIn("restart", (job["error"] or "").lower())

            # Upserting an analysis record should preserve existing report_available=1
            client = self._build_client(base)
            res = client.post(
                "/api/analyze/image",
                files={"file": ("keep_report.jpg", _make_jpeg_bytes(9), "image/jpeg")},
            ).json()
            aid = res["analysis_id"]
            self.assertEqual(client.post(f"/api/reports/{aid}").status_code, 200)

            save_analysis(DEFAULT_WORKSPACE_USER_ID, res, db_path=db_path)
            after = client.get(f"/api/results/{aid}").json()
            self.assertTrue(after["report_available"])

    def test_api_validation_and_error_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = self._build_client(Path(tmp))

            # Empty image upload -> 400
            empty = client.post(
                "/api/analyze/image",
                files={"file": ("empty.jpg", b"", "image/jpeg")},
            )
            self.assertEqual(empty.status_code, 400)

            # Unsupported extension -> 400
            bad_ext = client.post(
                "/api/analyze/image",
                files={"file": ("script.txt", b"not an image", "text/plain")},
            )
            self.assertEqual(bad_ext.status_code, 400)

            # Corrupted audio -> 400
            bad_aud = client.post(
                "/api/analyze/audio",
                files={"file": ("broken.wav", b"not a real wav container", "audio/wav")},
            )
            self.assertEqual(bad_aud.status_code, 400)

            # Invalid video sample interval -> 400
            bad_vid = client.post(
                "/api/analyze/video",
                data={"sample_interval_seconds": "999.0"},
                files={"file": ("clip.mp4", b"0000", "video/mp4")},
            )
            self.assertEqual(bad_vid.status_code, 400)

            # Missing resources -> 404
            self.assertEqual(client.get("/api/results/nonexistent").status_code, 404)
            self.assertEqual(client.get("/api/jobs/nonexistent").status_code, 404)
            self.assertEqual(client.post("/api/reports/nonexistent").status_code, 404)
            self.assertEqual(client.delete("/api/history/nonexistent").status_code, 404)
            self.assertEqual(client.get("/api/dashboard/summary?days=999").status_code, 422)


if __name__ == "__main__":
    unittest.main()
