"""Phase 3 tests: C2PA Content Credentials verification and provenance analysis."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.attribution.c2pa_verifier import C2PA_JUMBF_UUID, verify_c2pa_credentials
from app.attribution.image_attribution import analyze_image_attribution
from app.attribution.provenance_analyzer import analyze_provenance
from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_UNKNOWN,
    ATTRIBUTION_STATUS_VERIFIED,
)
from tests.test_phase2_image_attribution import (
    _build_minimal_jpeg,
    _build_minimal_png,
    _mock_existing_analysis,
)


def _valid_c2pa_reader_factory(**_kwargs):
    return {
        "active_manifest": "urn:uuid:test-manifest-1",
        "validation_status": [],
        "manifests": {
            "urn:uuid:test-manifest-1": {
                "claim_generator": "ChatGPT / GPT-4o",
                "signature_info": {"issuer": "OpenAI"},
                "assertions": [
                    {
                        "label": "c2pa.actions",
                        "data": {
                            "actions": [
                                {
                                    "action": "c2pa.created",
                                    "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                                    "softwareAgent": "OpenAI GPT-4o",
                                },
                                {
                                    "action": "c2pa.edited",
                                    "softwareAgent": "Adobe Photoshop 26.0",
                                },
                            ]
                        },
                    }
                ],
            }
        },
    }


def _invalid_c2pa_reader_factory(**_kwargs):
    return {
        "active_manifest": "urn:uuid:test-manifest-bad",
        "validation_status": [
            {
                "code": "assertion.dataHash.mismatch",
                "explanation": "Asset hash does not match signed C2PA dataHash.",
            }
        ],
        "manifests": {
            "urn:uuid:test-manifest-bad": {
                "claim_generator": "Adobe Firefly",
                "signature_info": {"issuer": "Adobe Inc."},
                "assertions": [
                    {
                        "label": "c2pa.actions",
                        "data": {
                            "actions": [
                                {"action": "c2pa.created", "softwareAgent": "Adobe Firefly"}
                            ]
                        },
                    }
                ],
            }
        },
    }


class TestPhase3C2PAProvenance(unittest.TestCase):
    """Verify C2PA Content Credentials verification and provenance integration."""

    def test_no_c2pa_manifest_reports_not_found(self) -> None:
        png = _build_minimal_png()
        res = verify_c2pa_credentials(raw_bytes=png, filename="plain.png", media_type="image")
        self.assertEqual(res["status"], "NOT_FOUND")
        self.assertFalse(res["verified"])
        self.assertFalse(res["c2pa_present"])

        prov = analyze_provenance(
            metadata={"exif_present": False, "xmp_present": False, "png_text_present": False},
            c2pa_result=res,
        )
        self.assertEqual(prov["provenance_status"], "NONE")

    def test_raw_jumbf_box_without_sdk_stays_unverified(self) -> None:
        jpg = _build_minimal_jpeg(include_c2pa_app11=True)
        res = analyze_image_attribution(
            jpg,
            filename="unverified_jumbf.jpg",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.90),
        )
        self.assertEqual(res["c2pa_verification"]["status"], "UNVERIFIED_MANIFEST")
        self.assertFalse(res["c2pa_verification"]["verified"])
        self.assertEqual(res["provenance_analysis"]["provenance_status"], "METADATA_ONLY")
        self.assertNotEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)

    def test_verified_c2pa_manifest_sets_verified_tool_and_editor(self) -> None:
        jpg = _build_minimal_jpeg(include_c2pa_app11=True)
        res = analyze_image_attribution(
            jpg,
            filename="signed.jpg",
            existing_analysis=_mock_existing_analysis(
                ai_pred="ai_generated",
                ai_conf=0.94,
                manip_pred="manipulated",
                manip_conf=0.81,
            ),
            c2pa_reader_factory=_valid_c2pa_reader_factory,
        )
        self.assertEqual(res["c2pa_verification"]["status"], "VERIFIED")
        self.assertTrue(res["c2pa_verification"]["verified"])
        self.assertEqual(res["provenance_analysis"]["provenance_status"], "VERIFIED")
        self.assertEqual(res["ai_generation_attribution"]["tool"], "ChatGPT / OpenAI")
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED)
        self.assertEqual(res["editing_application_attribution"]["application"], "Adobe Photoshop")
        self.assertEqual(
            res["editing_application_attribution"]["status"], ATTRIBUTION_STATUS_VERIFIED
        )

    def test_invalid_tampered_c2pa_manifest_never_grants_verified(self) -> None:
        png = _build_minimal_png(extra_chunks=[(b"caBX", b"c2pa-tampered-bytes")])
        res = analyze_image_attribution(
            png,
            filename="tampered.png",
            existing_analysis=_mock_existing_analysis(ai_pred="ai_generated", ai_conf=0.86),
            c2pa_reader_factory=_invalid_c2pa_reader_factory,
        )
        self.assertEqual(res["c2pa_verification"]["status"], "INVALID")
        self.assertFalse(res["c2pa_verification"]["verified"])
        self.assertEqual(res["provenance_analysis"]["provenance_status"], "INVALID")
        self.assertTrue(res["provenance_analysis"]["c2pa_tampered_or_invalid"])
        self.assertEqual(res["ai_generation_attribution"]["status"], ATTRIBUTION_STATUS_UNKNOWN)

    def test_mp4_isobmff_c2pa_uuid_box_detected(self) -> None:
        ftyp = struct.pack(">I", 20) + b"ftypisom" + struct.pack(">I", 512) + b"isom"
        uuid_payload = C2PA_JUMBF_UUID + b"c2pa manifest payload"
        uuid_box = struct.pack(">I", 8 + len(uuid_payload)) + b"uuid" + uuid_payload
        mp4_bytes = ftyp + uuid_box

        res = verify_c2pa_credentials(raw_bytes=mp4_bytes, filename="clip.mp4", media_type="video")
        self.assertTrue(res["c2pa_present"])
        self.assertIn("ISOBMFF_UUID_C2PA_JUMBF", res["markers"])
        self.assertEqual(res["status"], "UNVERIFIED_MANIFEST")
        self.assertFalse(res["verified"])


if __name__ == "__main__":
    unittest.main()
