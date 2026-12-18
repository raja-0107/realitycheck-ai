"""Phase 3: C2PA Content Credentials & JUMBF Provenance Verifier.

Uses open-source `c2pa-python` when installed for full cryptographic manifest
validation, paired with pure-Python JUMBF/C2PA container box scanning so missing
binary wheels on free-tier deployments never crash the application.
"""

from __future__ import annotations

import io
import json
import logging
import re
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.attribution.metadata_extractor import extract_cbor_and_printable_text
from app.attribution.tool_database import (
    AI_DIGITAL_SOURCE_URIS,
    AI_GENERATION_TOOLS,
    EDITING_APPLICATIONS,
    match_tool_signatures,
)

logger = logging.getLogger(__name__)

# Official C2PA JUMBF UUID in ISO-BMFF (MP4/MOV) `uuid` boxes: d8fec3d6-1b0e-483c-9297-5828877ec481
C2PA_JUMBF_UUID = bytes.fromhex("d8fec3d61b0e483c92975828877ec481")

# Validation status codes from c2pa-python that indicate invalid/tampered credentials
INVALID_C2PA_CODES = (
    "mismatch",
    "invalid",
    "tamper",
    "corrupt",
    "untrusted",
    "revoked",
    "expired",
    "malformed",
)


def _guess_mime_from_bytes(data: bytes, filename: Optional[str] = None) -> str:
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/mp4"
    if filename:
        lower = filename.lower()
        if lower.endswith((".jpg", ".jpeg")):
            return "image/jpeg"
        if lower.endswith(".png"):
            return "image/png"
        if lower.endswith(".webp"):
            return "image/webp"
        if lower.endswith(".mp4"):
            return "video/mp4"
        if lower.endswith(".mov"):
            return "video/quicktime"
        if lower.endswith(".wav"):
            return "audio/wav"
        if lower.endswith(".mp3"):
            return "audio/mpeg"
    return "application/octet-stream"


def scan_c2pa_containers(raw_bytes: bytes) -> Dict[str, Any]:
    """Pure-Python scan for JUMBF / C2PA containers across image, ISO-BMFF, and RIFF bytes."""
    markers: List[str] = []
    raw_snippets: List[str] = []

    if len(raw_bytes) < 12:
        return {"found": False, "markers": markers, "snippets": raw_snippets}

    # 1. JPEG APP11 (0xFFEB) JUMBF boxes
    if raw_bytes[:2] == b"\xff\xd8":
        pos = 2
        n = len(raw_bytes)
        while pos + 4 <= n:
            if raw_bytes[pos] != 0xFF:
                pos += 1
                continue
            while pos < n and raw_bytes[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw_bytes[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if marker == 0xDA:
                break
            if pos + 2 > n:
                break
            seg_len = struct.unpack_from(">H", raw_bytes, pos)[0]
            if seg_len < 2 or pos + seg_len > n:
                break
            payload = raw_bytes[pos + 2 : pos + seg_len]
            pos += seg_len
            if marker == 0xEB and (b"c2pa" in payload.lower() or b"jumb" in payload.lower()):
                markers.append("JPEG_APP11_JUMBF_C2PA")
                raw_snippets.append(extract_cbor_and_printable_text(payload, max_len=4000))

    # 2. PNG caBX / jumb / c2pa chunks
    elif raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        pos = 8
        n = len(raw_bytes)
        while pos + 12 <= n:
            length = struct.unpack_from(">I", raw_bytes, pos)[0]
            ctype = raw_bytes[pos + 4 : pos + 8]
            if pos + 12 + length > n:
                break
            cdata = raw_bytes[pos + 8 : pos + 8 + length]
            pos += 12 + length
            if ctype in (b"caBX", b"jumb", b"c2pa"):
                markers.append(f"PNG_CHUNK_{ctype.decode('latin-1', errors='replace')}")
                raw_snippets.append(extract_cbor_and_printable_text(cdata, max_len=4000))
            elif ctype == b"IEND":
                break

    # 3. RIFF (WEBP / WAV / AVI) JUMB/C2PA/XMP-C2PA chunks
    elif raw_bytes[:4] == b"RIFF":
        pos = 12
        n = len(raw_bytes)
        while pos + 8 <= n:
            fourcc = raw_bytes[pos : pos + 4]
            csize = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
            if pos + 8 + csize > n:
                break
            cdata = raw_bytes[pos + 8 : pos + 8 + csize]
            pos += 8 + csize + (csize % 2)
            low = cdata.lower()
            if fourcc in (b"C2PA", b"JUMB", b"jumb"):
                markers.append(f"RIFF_CHUNK_{fourcc.decode('latin-1', errors='replace')}")
                raw_snippets.append(extract_cbor_and_printable_text(cdata, max_len=4000))
            elif fourcc == b"XMP " and (
                b"c2pa" in low or b"jumb" in low or b"trainedalgorithmicmedia" in low or b"softwareagent" in low
            ):
                markers.append("RIFF_CHUNK_XMP_C2PA")
                raw_snippets.append(extract_cbor_and_printable_text(cdata, max_len=4000))
            elif fourcc not in (b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP", b"EXIF") and (
                b"c2pa" in low or b"jumb" in low or b"trainedalgorithmicmedia" in low
            ):
                markers.append(f"RIFF_CHUNK_{fourcc.decode('latin-1', errors='replace')}")
                raw_snippets.append(extract_cbor_and_printable_text(cdata, max_len=4000))

    # 4. ISO-BMFF (MP4 / MOV / M4A) top-level `uuid` / `jumb` / `c2pa` boxes
    elif len(raw_bytes) >= 12 and raw_bytes[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"uuid"):
        pos = 0
        n = len(raw_bytes)
        while pos + 8 <= n:
            box_size = struct.unpack_from(">I", raw_bytes, pos)[0]
            box_type = raw_bytes[pos + 4 : pos + 8]
            if box_size == 1 and pos + 16 <= n:
                box_size = struct.unpack_from(">Q", raw_bytes, pos + 8)[0]
                header_len = 16
            elif box_size == 0:
                box_size = n - pos
                header_len = 8
            else:
                header_len = 8
            if box_size < header_len or pos + box_size > n:
                break
            box_payload = raw_bytes[pos + header_len : pos + min(box_size, header_len + 65536)]
            if box_type == b"uuid" and len(box_payload) >= 16 and box_payload[:16] == C2PA_JUMBF_UUID:
                markers.append("ISOBMFF_UUID_C2PA_JUMBF")
                raw_snippets.append(extract_cbor_and_printable_text(box_payload[16:], max_len=4000))
            elif box_type in (b"jumb", b"c2pa") or b"c2pa" in box_payload[:64].lower():
                markers.append(f"ISOBMFF_BOX_{box_type.decode('latin-1', errors='replace')}")
                raw_snippets.append(extract_cbor_and_printable_text(box_payload, max_len=4000))
            pos += box_size

    # 5. Raw fallback scan when C2PA/JUMBF bytes reside outside standard chunk tables
    if not markers and (
        b"c2pa.converted" in raw_bytes
        or b"c2pa.created" in raw_bytes
        or b"trainedAlgorithmicMedia" in raw_bytes
    ):
        for tok in (b"jumb", b"c2pa", b"trainedAlgorithmicMedia"):
            idx = raw_bytes.find(tok)
            if idx != -1:
                win = raw_bytes[max(0, idx - 256) : min(len(raw_bytes), idx + 4096)]
                markers.append("EMBEDDED_JUMBF_C2PA_BYTES")
                raw_snippets.append(extract_cbor_and_printable_text(win, max_len=4000))
                break

    return {
        "found": len(markers) > 0,
        "markers": markers,
        "snippets": raw_snippets,
    }


def _extract_tools_from_manifest(
    manifest_store: Dict[str, Any],
    media_type: str,
) -> Tuple[Optional[str], Optional[str], List[str], Optional[str], Optional[str], Optional[str]]:
    """Inspect active C2PA manifest claims for generator, editor, actions, and DigitalSourceType."""
    active_label = manifest_store.get("active_manifest")
    manifests = manifest_store.get("manifests") or {}
    active = manifests.get(active_label) if isinstance(manifests, dict) else None
    if not isinstance(active, dict):
        # Fallback if simplified manifest dictionary passed directly
        active = manifest_store

    claim_generator = str(
        active.get("claim_generator")
        or (active.get("claim_generator_info") or [{}])[0].get("name", "")
        or ""
    ).strip() or None

    sig_info = active.get("signature_info") or {}
    signing_issuer = str(sig_info.get("issuer") or "").strip() or None

    actions: List[str] = []
    digital_source_type: Optional[str] = None
    field_map: Dict[str, str] = {}
    if claim_generator:
        field_map["c2pa.claim_generator"] = claim_generator
    if signing_issuer:
        field_map["c2pa.signature_issuer"] = signing_issuer

    assertions = active.get("assertions") or []
    for idx, assertion in enumerate(assertions):
        if not isinstance(assertion, dict):
            continue
        label = str(assertion.get("label") or "")
        data = assertion.get("data") or {}
        if "actions" in label and isinstance(data, dict):
            for a_idx, act in enumerate(data.get("actions") or []):
                if not isinstance(act, dict):
                    continue
                act_name = str(act.get("action") or "").strip()
                if act_name and act_name not in actions:
                    actions.append(act_name)
                sw_agent = act.get("softwareAgent")
                if isinstance(sw_agent, dict):
                    sw_agent = sw_agent.get("name") or json.dumps(sw_agent)
                if sw_agent:
                    field_map[f"c2pa.action[{a_idx}].softwareAgent"] = str(sw_agent)
                dst = act.get("digitalSourceType")
                if dst:
                    digital_source_type = str(dst)
                    field_map[f"c2pa.action[{a_idx}].digitalSourceType"] = digital_source_type
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and v.strip():
                    field_map[f"c2pa.{label}.{k}"] = v.strip()

    # Match against validated AI generator & editor signatures
    ai_matches = match_tool_signatures(media_type, field_map, AI_GENERATION_TOOLS)
    editor_matches = match_tool_signatures(media_type, field_map, EDITING_APPLICATIONS)

    ai_generator = ai_matches[0].tool_name if ai_matches else None
    editing_app = editor_matches[0].tool_name if editor_matches else None

    return (
        ai_generator,
        editing_app,
        actions,
        digital_source_type,
        claim_generator,
        signing_issuer,
    )


def _read_c2pa_with_sdk(
    raw_bytes: Optional[bytes],
    file_path: Optional[Path],
    filename: Optional[str],
    reader_factory: Optional[Any] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Invoke `c2pa-python` (or an injected test factory) to parse & validate Content Credentials."""
    if reader_factory is not None:
        try:
            manifest_json = reader_factory(raw_bytes=raw_bytes, file_path=file_path, filename=filename)
            if isinstance(manifest_json, str):
                return json.loads(manifest_json), None
            if isinstance(manifest_json, dict):
                return manifest_json, None
            return None, None
        except Exception as exc:
            return None, f"C2PA reader error ({type(exc).__name__}: {exc})"

    try:
        import c2pa  # type: ignore[import-not-found]
    except ImportError:
        return None, "c2pa_sdk_not_installed"

    try:
        mime = _guess_mime_from_bytes(raw_bytes or b"", filename=filename)
        if hasattr(c2pa, "Reader"):
            if raw_bytes is not None:
                with c2pa.Reader(mime, io.BytesIO(raw_bytes)) as reader:
                    return json.loads(reader.json()), None
            if file_path is not None and file_path.is_file():
                with c2pa.Reader(str(file_path)) as reader:
                    return json.loads(reader.json()), None
        elif hasattr(c2pa, "read_file"):
            if file_path is not None and file_path.is_file():
                raw = c2pa.read_file(str(file_path))
                return (json.loads(raw) if isinstance(raw, str) else raw), None
            if raw_bytes is not None:
                suffix = Path(filename or "media.bin").suffix or ".bin"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
                    tmp.write(raw_bytes)
                    tmp.flush()
                    raw = c2pa.read_file(tmp.name)
                    return (json.loads(raw) if isinstance(raw, str) else raw), None
    except Exception as exc:
        msg = str(exc)
        if "ManifestNotFound" in type(exc).__name__ or "not found" in msg.lower():
            return None, None
        return None, f"C2PA manifest read failed ({type(exc).__name__}: {msg[:180]})"

    return None, None


def verify_c2pa_credentials(
    raw_bytes: Optional[bytes] = None,
    file_path: Optional[Path] = None,
    filename: Optional[str] = None,
    media_type: str = "image",
    reader_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Verify embedded C2PA Content Credentials cleanly without fabricating trust."""
    if raw_bytes is None and file_path is not None and file_path.is_file():
        # Read bounded prefix/container bytes for marker scanning if file is huge
        size = file_path.stat().st_size
        if size <= 32 * 1024 * 1024:
            raw_bytes = file_path.read_bytes()
        else:
            with file_path.open("rb") as fp:
                raw_bytes = fp.read(2 * 1024 * 1024)

    container_scan = scan_c2pa_containers(raw_bytes or b"")
    manifest_store, sdk_note = _read_c2pa_with_sdk(
        raw_bytes=raw_bytes,
        file_path=file_path,
        filename=filename,
        reader_factory=reader_factory,
    )

    # Case 1: Full C2PA manifest store decoded (by c2pa-python or injected reader)
    if manifest_store:
        val_statuses = manifest_store.get("validation_status") or []
        failure_codes: List[str] = []
        for entry in val_statuses:
            if isinstance(entry, dict):
                code = str(entry.get("code") or "")
                explanation = str(entry.get("explanation") or "")
                combined = f"{code} {explanation}".lower()
                if any(tok in combined for tok in INVALID_C2PA_CODES):
                    failure_codes.append(code or explanation)

        # Also inspect validation_results.activeManifest.failure if using c2pa v2 schema
        val_results = manifest_store.get("validation_results") or {}
        active_val = val_results.get("activeManifest") if isinstance(val_results, dict) else None
        if isinstance(active_val, dict):
            for fail in active_val.get("failure") or []:
                if isinstance(fail, dict):
                    failure_codes.append(str(fail.get("code") or fail.get("explanation") or "validation_failure"))

        (
            ai_generator,
            editing_app,
            actions,
            digital_source_type,
            claim_generator,
            signing_issuer,
        ) = _extract_tools_from_manifest(manifest_store, media_type=media_type)

        is_verified = len(failure_codes) == 0
        status_label = "VERIFIED" if is_verified else "INVALID"

        if is_verified:
            summary = (
                f"C2PA Content Credentials verified"
                f"{f' (issuer: {signing_issuer})' if signing_issuer else ''}"
                f"{f', claim generator: {claim_generator}' if claim_generator else ''}."
            )
        else:
            summary = (
                "C2PA Content Credentials were found, but cryptographic validation failed "
                f"({', '.join(failure_codes[:3])})."
            )

        return {
            "status": status_label,
            "verified": is_verified,
            "c2pa_present": True,
            "sdk_available": True,
            "markers": container_scan["markers"],
            "claim_generator": claim_generator,
            "signing_issuer": signing_issuer,
            "actions": actions,
            "digital_source_type": digital_source_type,
            "ai_generator": ai_generator if is_verified else None,
            "editing_application": editing_app if is_verified else None,
            "unverified_ai_generator_claim": ai_generator if not is_verified else None,
            "unverified_editing_claim": editing_app if not is_verified else None,
            "validation_errors": failure_codes,
            "summary": summary,
        }

    # Case 2: Raw JUMBF/C2PA box exists in container, but cryptographic SDK unavailable or unreadable
    if container_scan["found"]:
        snippet_text = "\n".join(container_scan["snippets"])
        raw_field_map = {"c2pa.raw_container": snippet_text} if snippet_text.strip() else {}
        ai_matches = match_tool_signatures(media_type, raw_field_map, AI_GENERATION_TOOLS)
        ed_matches = match_tool_signatures(media_type, raw_field_map, EDITING_APPLICATIONS)
        dst_found = None
        for token in AI_DIGITAL_SOURCE_URIS:
            if token in snippet_text.lower():
                m = re.search(r"https?://[^\s\"'<>|]+", snippet_text)
                dst_found = m.group(0) if m else token
                break

        unverified_ai = ai_matches[0].tool_name if ai_matches else None
        unverified_ed = ed_matches[0].tool_name if ed_matches else None
        inferred_claim_gen = unverified_ai or unverified_ed

        note = (
            "c2pa-python is not installed so cryptographic signature verification could not run; "
            if sdk_note == "c2pa_sdk_not_installed"
            else (f"{sdk_note}; " if sdk_note else "")
        )
        return {
            "status": "UNVERIFIED_MANIFEST",
            "verified": False,
            "c2pa_present": True,
            "sdk_available": sdk_note != "c2pa_sdk_not_installed",
            "markers": container_scan["markers"],
            "claim_generator": inferred_claim_gen,
            "signing_issuer": None,
            "actions": [],
            "digital_source_type": dst_found,
            "ai_generator": None,
            "editing_application": None,
            "unverified_ai_generator_claim": unverified_ai,
            "unverified_editing_claim": unverified_ed,
            "validation_errors": [sdk_note] if sdk_note and sdk_note != "c2pa_sdk_not_installed" else [],
            "summary": (
                f"Embedded C2PA/JUMBF container markers detected ({', '.join(container_scan['markers'])}). "
                f"{note}Manifest is NOT cryptographically verified."
            ),
        }

    # Case 3: No C2PA credentials found
    if sdk_note and sdk_note != "c2pa_sdk_not_installed":
        return {
            "status": "INVALID",
            "verified": False,
            "c2pa_present": True,
            "sdk_available": True,
            "markers": [],
            "claim_generator": None,
            "signing_issuer": None,
            "actions": [],
            "digital_source_type": None,
            "ai_generator": None,
            "editing_application": None,
            "validation_errors": [sdk_note],
            "summary": f"C2PA credential parsing failed ({sdk_note}).",
        }

    return {
        "status": "NOT_FOUND",
        "verified": False,
        "c2pa_present": False,
        "sdk_available": sdk_note != "c2pa_sdk_not_installed",
        "markers": [],
        "claim_generator": None,
        "signing_issuer": None,
        "actions": [],
        "digital_source_type": None,
        "ai_generator": None,
        "editing_application": None,
        "validation_errors": [],
        "summary": "C2PA Content Credentials were not found in this file.",
    }
