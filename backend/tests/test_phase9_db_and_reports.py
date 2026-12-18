"""Phase 9 unit tests for attribution SQLite persistence, report builder, and FastAPI router."""

from __future__ import annotations

import ast
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.attribution.attribution_report import (
    ATTRIBUTION_DISCLAIMER,
    AttributionReportError,
    build_attribution_report_data,
    generate_attribution_pdf,
)
from app.attribution.image_attribution import analyze_image_attribution
from app.database.db import init_db
from app.database.repository import (
    create_user,
    delete_attribution_investigation,
    get_attribution_investigation,
    list_attribution_history,
    mark_attribution_report_generated,
    save_attribution_investigation,
    update_attribution_investigation_result,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class Phase9DbAndReportsTests(unittest.TestCase):
    def test_schema_creates_attribution_table_and_preserves_existing_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_phase9.db"
            init_db(db_path)
            conn = sqlite3.connect(str(db_path))
            try:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            finally:
                conn.close()

            for required in (
                "users",
                "revoked_tokens",
                "analyses",
                "jobs",
                "attribution_investigations",
            ):
                self.assertIn(required, tables)

    def test_attribution_persistence_crud_and_user_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "crud_phase9.db"
            init_db(db_path)
            create_user("usr_a", "Alice", "alice@example.com", "hash_a", db_path=db_path)
            create_user("usr_b", "Bob", "bob@example.com", "hash_b", db_path=db_path)

            fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 17
            result_a = analyze_image_attribution(
                image_bytes=fake_png,
                filename="photoshop_edit_sample.png",
                analysis_id="inv_a1",
                existing_analysis={
                    "analysis_id": "inv_a1",
                    "media_type": "image",
                    "status": "completed",
                    "file_information": {
                        "filename": "photoshop_edit_sample.png",
                        "format": "PNG",
                        "width": 512,
                        "height": 512,
                        "file_size_bytes": len(fake_png),
                    },
                    "ai_detection": {
                        "model": "EfficientNet-B0",
                        "predicted_class": "AI-Generated",
                        "confidence": 0.91,
                        "status": "completed",
                    },
                    "manipulation_detection": {
                        "model": "Manipulation Classifier",
                        "predicted_class": "Unmanipulated",
                        "confidence": 0.85,
                        "status": "completed",
                    },
                    "forensic_analysis": {},
                },
            )
            save_attribution_investigation("usr_a", result_a, db_path=db_path)

            # Owner can retrieve it; another user cannot
            rec_a = get_attribution_investigation("inv_a1", "usr_a", db_path=db_path)
            self.assertIsNotNone(rec_a)
            assert rec_a is not None
            self.assertEqual(rec_a["filename"], "photoshop_edit_sample.png")
            self.assertEqual(rec_a["ai_tool_status"], "UNKNOWN")
            self.assertFalse(rec_a["report_available"])

            self.assertIsNone(get_attribution_investigation("inv_a1", "usr_b", db_path=db_path))

            # Update JSON with Gemini explanation and mark PDF report generated
            updated_payload = dict(rec_a["result"])
            updated_payload["gemini_attribution_explanation"] = {
                "status": "completed",
                "model": "gemini-4-hydrogen",
                "overall_assessment": "Test Gemini assessment",
            }
            self.assertTrue(
                update_attribution_investigation_result(
                    "inv_a1", "usr_a", updated_payload, db_path=db_path
                )
            )
            pdf_file = Path(tmp) / "attribution_inv_a1.pdf"
            self.assertTrue(
                mark_attribution_report_generated("inv_a1", "usr_a", pdf_file, db_path=db_path)
            )

            rec_after = get_attribution_investigation("inv_a1", "usr_a", db_path=db_path)
            assert rec_after is not None
            self.assertTrue(rec_after["report_available"])
            self.assertEqual(
                rec_after["result"]["gemini_attribution_explanation"]["overall_assessment"],
                "Test Gemini assessment",
            )

            # History listing & wildcard-safe filtering
            history_a = list_attribution_history("usr_a", media_type="image", db_path=db_path)
            self.assertEqual(len(history_a), 1)
            self.assertEqual(history_a[0]["investigation_id"], "inv_a1")
            self.assertEqual(len(list_attribution_history("usr_a", search="%", db_path=db_path)), 0)
            self.assertEqual(
                len(list_attribution_history("usr_a", search="photoshop_edit", db_path=db_path)), 1
            )
            self.assertEqual(len(list_attribution_history("usr_b", db_path=db_path)), 0)

            # Delete isolated strictly by user
            self.assertIsNone(delete_attribution_investigation("inv_a1", "usr_b", db_path=db_path))
            self.assertIsNotNone(delete_attribution_investigation("inv_a1", "usr_a", db_path=db_path))
            self.assertIsNone(get_attribution_investigation("inv_a1", "usr_a", db_path=db_path))

    def test_build_attribution_report_data_and_missing_reportlab_error(self) -> None:
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 17
        attr = analyze_image_attribution(
            image_bytes=fake_png,
            filename="sample_report.png",
            analysis_id="inv_rep1",
            existing_analysis={
                "analysis_id": "inv_rep1",
                "media_type": "image",
                "status": "completed",
                "file_information": {
                    "filename": "sample_report.png",
                    "format": "PNG",
                    "width": 256,
                    "height": 256,
                    "file_size_bytes": len(fake_png),
                },
                "ai_detection": {"status": "unavailable", "predicted_class": None, "confidence": None},
                "manipulation_detection": {"status": "unavailable", "predicted_class": None, "confidence": None},
                "forensic_analysis": {},
            },
        )
        data = build_attribution_report_data(attr)
        self.assertEqual(data["investigation_id"], "inv_rep1")
        self.assertEqual(data["disclaimer"], ATTRIBUTION_DISCLAIMER)
        self.assertTrue(any(k == "Identified AI Tool" and v == "Unknown" for k, v in data["ai_tool_rows"]))
        self.assertTrue(
            any(k == "Identified Editing App" and v == "Unknown" for k, v in data["editor_rows"])
        )

        with self.assertRaises(AttributionReportError):
            build_attribution_report_data({})

        # Verify PDF error or creation cleanly depending on whether reportlab is installed
        with tempfile.TemporaryDirectory() as tmp:
            out_pdf = Path(tmp) / "out.pdf"
            try:
                import reportlab  # noqa: F401
                reportlab_present = True
            except ImportError:
                reportlab_present = False

            if reportlab_present:
                generated = generate_attribution_pdf(attr, out_pdf)
                self.assertTrue(generated.is_file())
            else:
                with self.assertRaises(AttributionReportError):
                    generate_attribution_pdf(attr, out_pdf)

    def test_attribution_router_route_order_and_paths(self) -> None:
        router_src = (REPO_ROOT / "backend" / "app" / "api" / "attribution_router.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(router_src)
        routes = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                        if dec.func.attr in {"get", "post", "delete", "put"} and dec.args:
                            val = dec.args[0]
                            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                                routes.append((dec.func.attr.upper(), val.value))

        self.assertIn(("POST", "/image"), routes)
        self.assertIn(("POST", "/video"), routes)
        self.assertIn(("POST", "/audio"), routes)
        self.assertIn(("GET", "/history"), routes)
        self.assertIn(("GET", "/{investigation_id}"), routes)
        self.assertIn(("POST", "/{investigation_id}/explain"), routes)
        self.assertIn(("GET", "/{investigation_id}/report"), routes)
        # Ensure /history precedes /{investigation_id} so FastAPI never masks /history
        self.assertLess(
            routes.index(("GET", "/history")),
            routes.index(("GET", "/{investigation_id}")),
        )


if __name__ == "__main__":
    unittest.main()
