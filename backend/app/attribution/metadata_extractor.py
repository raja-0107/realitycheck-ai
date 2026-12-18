"""Deep metadata extraction for Image, Video, and Audio attribution.

Extracts EXIF, XMP, PNG text/iTXt/zTXt chunks, WebP RIFF chunks, IPTC/APP13 hints,
and embedded JUMBF/C2PA markers using Pillow + pure-Python binary parsers + optional ExifTool.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_XMP_BYTES = 512 * 1024
MAX_TEXT_VALUE_LEN = 2000

# Standard TIFF/EXIF tag IDs used in pure-Python fallback + Pillow enrichment
EXIF_TAG_NAMES: Dict[int, str] = {
    0x010E: "ImageDescription",
    0x010F: "Make",
    0x0110: "Model",
    0x0112: "Orientation",
    0x0131: "Software",
    0x0132: "DateTime",
    0x013B: "Artist",
    0x8298: "Copyright",
    0x8769: "ExifOffset",
    0x8825: "GPSInfo",
    0x9003: "DateTimeOriginal",
    0x9004: "DateTimeDigitized",
    0x9286: "UserComment",
    0xA433: "LensMake",
    0xA434: "LensModel",
    0x000B: "ProcessingSoftware",
}


def compute_sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw media bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(file_path: Path) -> str:
    """Stream-compute SHA-256 hex digest for large files without excessive RAM."""
    h = hashlib.sha256()
    with file_path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _clean_text(value: Any, max_len: int = MAX_TEXT_VALUE_LEN) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    cleaned = text.replace("\x00", "").strip()
    return cleaned[:max_len]


def extract_cbor_and_printable_text(raw_bytes: bytes, max_len: int = 8000) -> str:
    """Extract clean printable ASCII/UTF-8 tokens and decode short CBOR text strings from JUMBF/C2PA blobs.

    Handles glued CBOR length prefixes (0x61..0x77, which map to lowercase 'a'..'w' such as
    'dnamejOpenAI' or 'nc2pa.convertedmsoftwareAgent') so signature matchers see 'name OpenAI'
    and 'c2pa.converted softwareAgent'.
    """
    if not raw_bytes:
        return ""
    tokens: List[str] = []
    n = len(raw_bytes)
    i = 0
    # Pass 1: extract valid CBOR major-type-3 short UTF-8 text strings (len 3..23)
    while i < n:
        b = raw_bytes[i]
        if 0x63 <= b <= 0x77:
            str_len = b - 0x60
            end = i + 1 + str_len
            if end <= n:
                seg = raw_bytes[i + 1 : end]
                if all(32 <= ch <= 126 for ch in seg):
                    tok = seg.decode("ascii", errors="ignore").strip()
                    if len(tok) >= 3:
                        tokens.append(tok)
                    i = end
                    continue
        elif b == 0x78 and i + 2 <= n:
            str_len = raw_bytes[i + 1]
            end = i + 2 + str_len
            if 3 <= str_len <= 180 and end <= n:
                seg = raw_bytes[i + 2 : end]
                if all(32 <= ch <= 126 for ch in seg):
                    tok = seg.decode("ascii", errors="ignore").strip()
                    if tok:
                        tokens.append(tok)
                    i = end
                    continue
        i += 1

    # Pass 2: collect general printable ASCII runs (URLs, JSON keys, vendor strings)
    for m in re.finditer(rb"[\x20-\x7e]{4,}", raw_bytes):
        run = m.group(0).decode("ascii", errors="ignore").strip()
        if not run:
            continue
        tokens.append(run)
        # Also split camelCase / single-lowercase-prefix seams like 'dnamejOpenAI' -> 'OpenAI'
        for sub in re.finditer(r"(?<=[a-z])[A-Z][A-Za-z0-9._-]{2,}", run):
            tokens.append(sub.group(0))

    # Deduplicate while preserving order
    seen = set()
    ordered: List[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return " | ".join(ordered)[:max_len]


def _detect_container_format(data: bytes) -> str:
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return "UNKNOWN"


def _parse_tiff_exif_raw(tiff_bytes: bytes) -> Tuple[Dict[str, Any], bool]:
    """Pure-Python minimal TIFF/EXIF IFD parser for Make/Model/Software/DateTime/GPS."""
    if len(tiff_bytes) < 8:
        return {}, False
    byte_order = tiff_bytes[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return {}, False

    magic = struct.unpack_from(f"{endian}H", tiff_bytes, 2)[0]
    if magic != 42:
        return {}, False

    first_ifd_offset = struct.unpack_from(f"{endian}I", tiff_bytes, 4)[0]
    extracted: Dict[str, Any] = {}
    gps_present = False

    def _read_ifd(offset: int, depth: int = 0) -> None:
        nonlocal gps_present
        if depth > 2 or offset <= 0 or offset + 2 > len(tiff_bytes):
            return
        count = struct.unpack_from(f"{endian}H", tiff_bytes, offset)[0]
        pos = offset + 2
        for _ in range(min(count, 256)):
            if pos + 12 > len(tiff_bytes):
                break
            tag_id, field_type, num_values, val_or_offset = struct.unpack_from(
                f"{endian}HHII", tiff_bytes, pos
            )
            pos += 12
            if tag_id == 0x8825:
                gps_present = True
                continue
            if tag_id == 0x8769:
                _read_ifd(val_or_offset, depth + 1)
                continue
            tag_name = EXIF_TAG_NAMES.get(tag_id)
            if not tag_name:
                continue
            # ASCII type (2) or Undefined UserComment (7)
            if field_type in (2, 7) and num_values > 0:
                if num_values <= 4:
                    raw_val = struct.pack(f"{endian}I", val_or_offset)[:num_values]
                elif val_or_offset + num_values <= len(tiff_bytes):
                    raw_val = tiff_bytes[val_or_offset : val_or_offset + num_values]
                else:
                    continue
                if tag_id == 0x9286 and raw_val.startswith((b"ASCII\x00\x00\x00", b"UNICODE\x00")):
                    raw_val = raw_val[8:]
                val_str = _clean_text(raw_val, max_len=300)
                if val_str:
                    extracted[tag_name] = val_str
            elif field_type in (3, 4) and num_values == 1:
                if field_type == 3:
                    val = struct.unpack_from(
                        f"{endian}H", struct.pack(f"{endian}I", val_or_offset), 0
                    )[0]
                else:
                    val = val_or_offset
                extracted[tag_name] = val

    _read_ifd(first_ifd_offset)
    return extracted, gps_present


def _parse_xmp_xml(xml_text: str) -> Dict[str, Any]:
    """Safely parse XMP XML packet and extract creator, history agents, and source tags."""
    trimmed = xml_text.strip()
    if not trimmed:
        return {}
    start_idx = trimmed.find("<x:xmpmeta")
    if start_idx == -1:
        start_idx = trimmed.find("<rdf:RDF")
    if start_idx != -1:
        trimmed = trimmed[start_idx:]
    end_idx = trimmed.rfind("</x:xmpmeta>")
    if end_idx != -1:
        trimmed = trimmed[: end_idx + len("</x:xmpmeta>")]
    else:
        rdf_end = trimmed.rfind("</rdf:RDF>")
        if rdf_end != -1:
            trimmed = trimmed[: rdf_end + len("</rdf:RDF>")]

    result: Dict[str, Any] = {
        "creator_tools": [],
        "software_agents": [],
        "digital_source_types": [],
        "credits": [],
        "descriptions": [],
        "creators": [],
        "history_actions": [],
        "other_fields": {},
    }

    def _record_fallback_regex(raw_xml: str) -> None:
        attr_patterns = (
            (r"CreatorTool\s*=\s*[\"']([^\"']+)[\"']", "creator_tools"),
            (r"<[^>]*CreatorTool[^>]*>([^<]+)<", "creator_tools"),
            (r"softwareAgent\s*=\s*[\"']([^\"']+)[\"']", "software_agents"),
            (r"<[^>]*softwareAgent[^>]*>([^<]+)<", "software_agents"),
            (r"DigitalSourceType\s*=\s*[\"']([^\"']+)[\"']", "digital_source_types"),
            (r"<[^>]*DigitalSourceType[^>]*>([^<]+)<", "digital_source_types"),
            (r"Credit\s*=\s*[\"']([^\"']+)[\"']", "credits"),
            (r"<[^>]*Credit[^>]*>([^<]+)<", "credits"),
        )
        for pat, target_key in attr_patterns:
            for m in re.finditer(pat, raw_xml, flags=re.IGNORECASE):
                val = _clean_text(m.group(1), max_len=500)
                if val and val not in result[target_key]:
                    result[target_key].append(val)

    try:
        root = ET.fromstring(trimmed[:MAX_XMP_BYTES])
    except ET.ParseError:
        _record_fallback_regex(trimmed[:MAX_XMP_BYTES])
        return result

    def _local_name(tag_or_attr: str) -> str:
        if "}" in tag_or_attr:
            return tag_or_attr.split("}", 1)[1]
        if ":" in tag_or_attr:
            return tag_or_attr.split(":", 1)[1]
        return tag_or_attr

    def _record(key_name: str, val: str) -> None:
        clean_val = _clean_text(val, max_len=500)
        if not clean_val:
            return
        lname = _local_name(key_name).lower()
        if lname == "creatortool" and clean_val not in result["creator_tools"]:
            result["creator_tools"].append(clean_val)
        elif lname == "softwareagent" and clean_val not in result["software_agents"]:
            result["software_agents"].append(clean_val)
        elif lname == "digitalsourcetype" and clean_val not in result["digital_source_types"]:
            result["digital_source_types"].append(clean_val)
        elif lname == "credit" and clean_val not in result["credits"]:
            result["credits"].append(clean_val)
        elif lname == "description" and clean_val not in result["descriptions"]:
            result["descriptions"].append(clean_val)
        elif lname == "creator" and clean_val not in result["creators"]:
            result["creators"].append(clean_val)
        elif lname == "action" and clean_val not in result["history_actions"]:
            result["history_actions"].append(clean_val)
        elif lname in {"source", "software", "generator", "model", "ai_model", "title", "format", "producer"}:
            result["other_fields"][lname] = clean_val

    for elem in root.iter():
        for attr_k, attr_v in elem.attrib.items():
            _record(attr_k, attr_v)
        if elem.text and elem.text.strip():
            _record(elem.tag, elem.text)

    return result


def _scan_jpeg_segments(data: bytes) -> Dict[str, Any]:
    """Scan JPEG markers for EXIF, XMP, IPTC/APP13, JUMBF/C2PA APP11, and COM."""
    out: Dict[str, Any] = {
        "exif_raw_bytes": None,
        "xmp_packets": [],
        "comments": [],
        "iptc_present": False,
        "iptc_strings": [],
        "c2pa_markers": [],
    }
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return out

    pos = 2
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1

        # Standalone markers (SOI, EOI, RST0-7, TEM) or SOS (start of image scan)
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA:  # Start of Scan -> header segments complete
            break
        if pos + 2 > n:
            break
        seg_len = struct.unpack_from(">H", data, pos)[0]
        if seg_len < 2 or pos + seg_len > n:
            break
        payload = data[pos + 2 : pos + seg_len]
        pos += seg_len

        if marker == 0xE1:  # APP1 (EXIF or XMP)
            if payload.startswith(b"Exif\x00\x00") and out["exif_raw_bytes"] is None:
                out["exif_raw_bytes"] = payload[6:]
            elif payload.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                xmp_str = payload[len(b"http://ns.adobe.com/xap/1.0/\x00") :].decode(
                    "utf-8", errors="replace"
                )
                if xmp_str.strip():
                    out["xmp_packets"].append(xmp_str)
        elif marker == 0xED:  # APP13 (Photoshop 8BIM / IPTC)
            if b"Photoshop" in payload[:32] or b"8BIM" in payload:
                out["iptc_present"] = True
                if b"Adobe Photoshop" in payload:
                    out["iptc_strings"].append("Adobe Photoshop")
        elif marker == 0xEB:  # APP11 (JUMBF / C2PA box)
            if b"c2pa" in payload.lower() or b"jumb" in payload.lower():
                out["c2pa_markers"].append("JPEG_APP11_JUMBF_C2PA")
                cbor_text = extract_cbor_and_printable_text(payload)
                if cbor_text:
                    out.setdefault("c2pa_raw_texts", []).append(cbor_text)
        elif marker == 0xFE:  # COM
            comment_str = _clean_text(payload, max_len=500)
            if comment_str:
                out["comments"].append(comment_str)

    return out


def _scan_png_chunks(data: bytes) -> Dict[str, Any]:
    """Scan PNG chunks for tEXt, zTXt, iTXt, eXIf, and C2PA/JUMBF (caBX/jumb)."""
    out: Dict[str, Any] = {
        "text_chunks": {},
        "xmp_packets": [],
        "exif_raw_bytes": None,
        "c2pa_markers": [],
    }
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return out

    pos = 8
    n = len(data)
    while pos + 12 <= n:
        length = struct.unpack_from(">I", data, pos)[0]
        chunk_type = data[pos + 4 : pos + 8].decode("latin-1", errors="replace")
        if pos + 12 + length > n:
            break
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if chunk_type == "tEXt" and b"\x00" in chunk_data:
            key_b, val_b = chunk_data.split(b"\x00", 1)
            key = _clean_text(key_b.decode("latin-1", errors="replace"), max_len=120)
            val = _clean_text(val_b.decode("utf-8", errors="replace"))
            if key == "XML:com.adobe.xmp" and val:
                out["xmp_packets"].append(val)
            elif key and val:
                out["text_chunks"][key] = val
        elif chunk_type == "zTXt" and b"\x00" in chunk_data:
            key_b, rest = chunk_data.split(b"\x00", 1)
            if len(rest) >= 2 and rest[0] == 0:
                try:
                    val_b = zlib.decompress(rest[1:])
                    key = _clean_text(key_b.decode("latin-1", errors="replace"), max_len=120)
                    val = _clean_text(val_b.decode("utf-8", errors="replace"))
                    if key == "XML:com.adobe.xmp" and val:
                        out["xmp_packets"].append(val)
                    elif key and val:
                        out["text_chunks"][key] = val
                except Exception:
                    pass
        elif chunk_type == "iTXt" and b"\x00" in chunk_data:
            key_b, rest = chunk_data.split(b"\x00", 1)
            key = _clean_text(key_b.decode("utf-8", errors="replace"), max_len=120)
            if len(rest) >= 2:
                comp_flag = rest[0]
                after_flags = rest[2:]
                parts = after_flags.split(b"\x00", 2)
                if len(parts) == 3:
                    raw_text = parts[2]
                    if comp_flag == 1:
                        try:
                            raw_text = zlib.decompress(raw_text)
                        except Exception:
                            raw_text = b""
                    val = _clean_text(raw_text.decode("utf-8", errors="replace"), max_len=MAX_XMP_BYTES)
                    if key == "XML:com.adobe.xmp" and val:
                        out["xmp_packets"].append(val)
                    elif key and val:
                        out["text_chunks"][key] = val[:MAX_TEXT_VALUE_LEN]
        elif chunk_type == "eXIf":
            out["exif_raw_bytes"] = chunk_data
        elif chunk_type in ("caBX", "jumb", "c2pa"):
            out["c2pa_markers"].append(f"PNG_CHUNK_{chunk_type}")
            cbor_text = extract_cbor_and_printable_text(chunk_data)
            if cbor_text:
                out.setdefault("c2pa_raw_texts", []).append(cbor_text)
        elif chunk_type == "IEND":
            break

    return out


def _scan_webp_chunks(data: bytes) -> Dict[str, Any]:
    """Scan RIFF WebP chunks for EXIF, XMP, and C2PA/JUMB markers."""
    out: Dict[str, Any] = {
        "exif_raw_bytes": None,
        "xmp_packets": [],
        "c2pa_markers": [],
        "c2pa_raw_texts": [],
    }
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return out

    pos = 12
    n = len(data)
    while pos + 8 <= n:
        fourcc = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        if pos + 8 + chunk_size > n:
            break
        payload = data[pos + 8 : pos + 8 + chunk_size]
        pos += 8 + chunk_size + (chunk_size % 2)  # RIFF chunks are word-aligned

        if fourcc == b"EXIF":
            raw = payload[6:] if payload.startswith(b"Exif\x00\x00") else payload
            out["exif_raw_bytes"] = raw
        elif fourcc == b"XMP ":
            xmp_str = payload.decode("utf-8", errors="replace").strip("\x00 ")
            if xmp_str:
                out["xmp_packets"].append(xmp_str)
            low = payload.lower()
            if b"c2pa" in low or b"jumb" in low or b"trainedalgorithmicmedia" in low or b"softwareagent" in low:
                out["c2pa_markers"].append("WEBP_CHUNK_XMP_C2PA")
                cbor_text = extract_cbor_and_printable_text(payload)
                if cbor_text:
                    out["c2pa_raw_texts"].append(cbor_text)
        elif fourcc in (b"C2PA", b"JUMB", b"jumb"):
            out["c2pa_markers"].append(f"WEBP_CHUNK_{fourcc.decode('latin-1', errors='replace')}")
            cbor_text = extract_cbor_and_printable_text(payload)
            if cbor_text:
                out["c2pa_raw_texts"].append(cbor_text)
        elif fourcc not in (b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP"):
            low = payload.lower()
            if b"c2pa" in low or b"jumb" in low or b"trainedalgorithmicmedia" in low:
                out["c2pa_markers"].append(f"WEBP_CHUNK_{fourcc.decode('latin-1', errors='replace')}")
                cbor_text = extract_cbor_and_printable_text(payload)
                if cbor_text:
                    out["c2pa_raw_texts"].append(cbor_text)

    return out


def _run_exiftool_optional(file_path: Path) -> Dict[str, Any]:
    """Run exiftool JSON probe when installed on PATH (non-fatal if absent)."""
    if not shutil.which("exiftool"):
        return {}
    try:
        proc = subprocess.run(
            ["exiftool", "-j", "-G1", "-s", str(file_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                safe_dict: Dict[str, Any] = {}
                for k, v in parsed[0].items():
                    kl = k.lower()
                    if "gps" in kl or "latitude" in kl or "longitude" in kl:
                        continue
                    safe_dict[k] = _clean_text(v, max_len=400) if isinstance(v, (str, bytes)) else v
                return safe_dict
    except Exception:
        return {}
    return {}


def extract_image_metadata(
    image_bytes: bytes,
    filename: Optional[str] = None,
    file_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract comprehensive non-destructive EXIF, XMP, PNG/WebP chunks, IPTC, and C2PA markers."""
    sha256 = compute_sha256_bytes(image_bytes)
    container = _detect_container_format(image_bytes)

    exif_fields: Dict[str, Any] = {}
    gps_present = False
    xmp_packets: List[str] = []
    png_text_chunks: Dict[str, str] = {}
    jpeg_comments: List[str] = []
    iptc_present = False
    iptc_strings: List[str] = []
    c2pa_markers: List[str] = []

    c2pa_raw_texts: List[str] = []

    if container == "JPEG":
        jpeg_scan = _scan_jpeg_segments(image_bytes)
        xmp_packets.extend(jpeg_scan["xmp_packets"])
        jpeg_comments.extend(jpeg_scan["comments"])
        iptc_present = bool(jpeg_scan["iptc_present"])
        iptc_strings.extend(jpeg_scan["iptc_strings"])
        c2pa_markers.extend(jpeg_scan["c2pa_markers"])
        c2pa_raw_texts.extend(jpeg_scan.get("c2pa_raw_texts") or [])
        if jpeg_scan["exif_raw_bytes"]:
            raw_exif, raw_gps = _parse_tiff_exif_raw(jpeg_scan["exif_raw_bytes"])
            exif_fields.update(raw_exif)
            gps_present = gps_present or raw_gps
    elif container == "PNG":
        png_scan = _scan_png_chunks(image_bytes)
        png_text_chunks.update(png_scan["text_chunks"])
        xmp_packets.extend(png_scan["xmp_packets"])
        c2pa_markers.extend(png_scan["c2pa_markers"])
        c2pa_raw_texts.extend(png_scan.get("c2pa_raw_texts") or [])
        if png_scan["exif_raw_bytes"]:
            raw_exif, raw_gps = _parse_tiff_exif_raw(png_scan["exif_raw_bytes"])
            exif_fields.update(raw_exif)
            gps_present = gps_present or raw_gps
    elif container == "WEBP":
        webp_scan = _scan_webp_chunks(image_bytes)
        xmp_packets.extend(webp_scan["xmp_packets"])
        c2pa_markers.extend(webp_scan["c2pa_markers"])
        c2pa_raw_texts.extend(webp_scan.get("c2pa_raw_texts") or [])
        if webp_scan["exif_raw_bytes"]:
            raw_exif, raw_gps = _parse_tiff_exif_raw(webp_scan["exif_raw_bytes"])
            exif_fields.update(raw_exif)
            gps_present = gps_present or raw_gps

    # Fallback bounded scan if raw image contains trailing JUMBF/C2PA bytes outside parsed chunks
    if not c2pa_raw_texts and (
        b"c2pa.converted" in image_bytes
        or b"c2pa.created" in image_bytes
        or b"trainedAlgorithmicMedia" in image_bytes
    ):
        for tok in (b"jumb", b"c2pa", b"trainedAlgorithmicMedia"):
            idx = image_bytes.find(tok)
            if idx != -1:
                win = image_bytes[max(0, idx - 256) : min(len(image_bytes), idx + 4096)]
                extracted = extract_cbor_and_printable_text(win)
                if extracted:
                    c2pa_raw_texts.append(extracted)
                if not c2pa_markers:
                    c2pa_markers.append("EMBEDDED_JUMBF_C2PA_BYTES")
                break

    # Enrich with Pillow when installed
    pillow_width: Optional[int] = None
    pillow_height: Optional[int] = None
    try:
        from PIL import ExifTags, Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            pillow_width, pillow_height = img.size
            pil_exif = img.getexif()
            if pil_exif:
                for tag_id, val in pil_exif.items():
                    name = str(ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}"))
                    if name == "GPSInfo":
                        gps_present = True
                        continue
                    if name not in exif_fields:
                        cleaned = _clean_text(val, max_len=300)
                        if cleaned:
                            exif_fields[name] = cleaned
                try:
                    sub_ifd = pil_exif.get_ifd(0x8769)
                    if sub_ifd:
                        for sub_id, sub_val in sub_ifd.items():
                            sub_name = str(ExifTags.TAGS.get(sub_id, f"Tag_{sub_id}"))
                            if sub_name not in exif_fields:
                                cleaned = _clean_text(sub_val, max_len=300)
                                if cleaned:
                                    exif_fields[sub_name] = cleaned
                except Exception:
                    pass
    except Exception:
        pass

    # Parse XMP XML packets
    merged_xmp: Dict[str, Any] = {
        "xmp_present": len(xmp_packets) > 0,
        "creator_tools": [],
        "software_agents": [],
        "digital_source_types": [],
        "credits": [],
        "descriptions": [],
        "creators": [],
        "history_actions": [],
        "other_fields": {},
    }
    for pkt in xmp_packets:
        parsed_pkt = _parse_xmp_xml(pkt)
        for list_key in (
            "creator_tools",
            "software_agents",
            "digital_source_types",
            "credits",
            "descriptions",
            "creators",
            "history_actions",
        ):
            for item in parsed_pkt.get(list_key, []):
                if item not in merged_xmp[list_key]:
                    merged_xmp[list_key].append(item)
        merged_xmp["other_fields"].update(parsed_pkt.get("other_fields", {}))

    # Optional external ExifTool enrichment
    exiftool_data = _run_exiftool_optional(file_path) if file_path and file_path.is_file() else {}

    # Build normalized searchable field map for tool attribution
    searchable_fields: Dict[str, str] = {}
    for k, v in exif_fields.items():
        if v is not None and str(v).strip():
            searchable_fields[f"exif.{k}"] = str(v).strip()

    for idx, val in enumerate(merged_xmp["creator_tools"]):
        searchable_fields[f"xmp.CreatorTool[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["software_agents"]):
        searchable_fields[f"xmp.SoftwareAgent[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["digital_source_types"]):
        searchable_fields[f"xmp.DigitalSourceType[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["credits"]):
        searchable_fields[f"xmp.Credit[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["descriptions"]):
        searchable_fields[f"xmp.Description[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["creators"]):
        searchable_fields[f"xmp.Creator[{idx}]"] = val
    for k, v in merged_xmp["other_fields"].items():
        searchable_fields[f"xmp.{k}"] = str(v)

    for k, v in png_text_chunks.items():
        if v:
            searchable_fields[f"png.{k}"] = v
    for idx, comment in enumerate(jpeg_comments):
        searchable_fields[f"jpeg.comment[{idx}]"] = comment
    for idx, iptc_val in enumerate(iptc_strings):
        searchable_fields[f"iptc.tag[{idx}]"] = iptc_val
    for k, v in exiftool_data.items():
        if isinstance(v, str) and v.strip():
            searchable_fields[f"exiftool.{k}"] = v.strip()
    for idx, c2pa_txt in enumerate(c2pa_raw_texts):
        if c2pa_txt.strip():
            searchable_fields[f"c2pa.raw_strings[{idx}]"] = c2pa_txt.strip()

    # Check PNG / XMP JSON strings for ComfyUI / SDXL embedded cues
    has_c2pa_marker = len(c2pa_markers) > 0 or any(
        "c2pa" in str(k).lower() or "c2pa" in str(v).lower()
        for k, v in searchable_fields.items()
    )
    if has_c2pa_marker and not c2pa_markers:
        c2pa_markers.append("METADATA_C2PA_REFERENCE")

    exif_present = len(exif_fields) > 0 or gps_present

    return {
        "media_type": "image",
        "filename": filename or "upload",
        "sha256": sha256,
        "file_size_bytes": len(image_bytes),
        "container_format": container,
        "dimensions": (
            {"width": pillow_width, "height": pillow_height}
            if pillow_width and pillow_height
            else None
        ),
        "exif_present": exif_present,
        "exif_fields": exif_fields,
        "gps_present": gps_present,
        "xmp_present": merged_xmp["xmp_present"],
        "xmp_summary": merged_xmp,
        "png_text_present": len(png_text_chunks) > 0,
        "png_text_chunks": png_text_chunks,
        "jpeg_comments": jpeg_comments,
        "iptc_present": iptc_present,
        "c2pa_markers_found": len(c2pa_markers) > 0,
        "c2pa_markers": c2pa_markers,
        "exiftool_used": bool(exiftool_data),
        "searchable_fields": searchable_fields,
    }


def _run_ffprobe_full(media_path: Path) -> Dict[str, Any]:
    """Run ffprobe returning complete format + all stream headers and tags."""
    if not shutil.which("ffprobe"):
        return {}
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        return {}
    return {}


def _extract_embedded_xmp_from_file(file_path: Path, window_bytes: int = 512 * 1024) -> List[str]:
    """Scan bounded header and trailer windows of binary media files for embedded XMP XML packets."""
    packets: List[str] = []
    try:
        size = file_path.stat().st_size
        with file_path.open("rb") as fp:
            head = fp.read(window_bytes)
            chunks = [head]
            if size > window_bytes:
                fp.seek(max(0, size - window_bytes))
                chunks.append(fp.read(window_bytes))
    except OSError:
        return packets

    for buf in chunks:
        text = buf.decode("utf-8", errors="ignore")
        start = 0
        while True:
            idx = text.find("<x:xmpmeta", start)
            if idx == -1:
                idx = text.find("<rdf:RDF", start)
            if idx == -1:
                break
            end_xmp = text.find("</x:xmpmeta>", idx)
            if end_xmp != -1:
                packets.append(text[idx : end_xmp + len("</x:xmpmeta>")])
                start = end_xmp + 12
                continue
            end_rdf = text.find("</rdf:RDF>", idx)
            if end_rdf != -1:
                packets.append(text[idx : end_rdf + len("</rdf:RDF>")])
                start = end_rdf + 10
                continue
            break
    return packets


def extract_video_metadata_attribution(
    video_path: Path,
    original_filename: Optional[str] = None,
    ffprobe_output: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract container format tags, separate video/audio stream metadata, XMP, and SHA-256 for videos."""
    sha256 = compute_sha256_file(video_path)
    file_size = video_path.stat().st_size
    ext = Path(original_filename or video_path.name).suffix.lower() or video_path.suffix.lower()

    probe = ffprobe_output if ffprobe_output is not None else _run_ffprobe_full(video_path)
    fmt = probe.get("format") or {}
    streams = probe.get("streams") or []

    video_streams = [s for s in streams if str(s.get("codec_type", "")).lower() == "video"]
    audio_streams = [s for s in streams if str(s.get("codec_type", "")).lower() == "audio"]

    v0 = video_streams[0] if video_streams else {}
    a0 = audio_streams[0] if audio_streams else {}

    format_tags = {
        str(k): _clean_text(v, max_len=500)
        for k, v in (fmt.get("tags") or {}).items()
        if v is not None and str(v).strip()
    }
    video_stream_tags = {
        str(k): _clean_text(v, max_len=300)
        for k, v in (v0.get("tags") or {}).items()
        if v is not None and str(v).strip()
    }
    audio_stream_tags = {
        str(k): _clean_text(v, max_len=300)
        for k, v in (a0.get("tags") or {}).items()
        if v is not None and str(v).strip()
    }

    xmp_packets = _extract_embedded_xmp_from_file(video_path)
    merged_xmp: Dict[str, Any] = {
        "xmp_present": len(xmp_packets) > 0,
        "creator_tools": [],
        "software_agents": [],
        "digital_source_types": [],
        "credits": [],
        "descriptions": [],
        "creators": [],
        "history_actions": [],
        "other_fields": {},
    }
    for pkt in xmp_packets:
        parsed_pkt = _parse_xmp_xml(pkt)
        for list_key in (
            "creator_tools",
            "software_agents",
            "digital_source_types",
            "credits",
            "descriptions",
            "creators",
            "history_actions",
        ):
            for item in parsed_pkt.get(list_key, []):
                if item not in merged_xmp[list_key]:
                    merged_xmp[list_key].append(item)
        merged_xmp["other_fields"].update(parsed_pkt.get("other_fields", {}))

    exiftool_data = _run_exiftool_optional(video_path) if ffprobe_output is None else {}

    searchable_fields: Dict[str, str] = {}
    for k, v in format_tags.items():
        searchable_fields[f"video.format.{k}"] = v
    for k, v in video_stream_tags.items():
        searchable_fields[f"video.vstream.{k}"] = v
    for k, v in audio_stream_tags.items():
        searchable_fields[f"video.astream.{k}"] = v
    for idx, val in enumerate(merged_xmp["creator_tools"]):
        searchable_fields[f"xmp.CreatorTool[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["software_agents"]):
        searchable_fields[f"xmp.SoftwareAgent[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["digital_source_types"]):
        searchable_fields[f"xmp.DigitalSourceType[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["credits"]):
        searchable_fields[f"xmp.Credit[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["descriptions"]):
        searchable_fields[f"xmp.Description[{idx}]"] = val
    for k, v in merged_xmp["other_fields"].items():
        searchable_fields[f"xmp.{k}"] = str(v)
    for k, v in exiftool_data.items():
        if isinstance(v, str) and v.strip():
            searchable_fields[f"exiftool.{k}"] = v.strip()

    video_stream_info = {
        "present": bool(video_streams),
        "stream_count": len(video_streams),
        "codec": v0.get("codec_name"),
        "codec_long_name": v0.get("codec_long_name"),
        "codec_tag": v0.get("codec_tag_string"),
        "width": v0.get("width"),
        "height": v0.get("height"),
        "r_frame_rate": v0.get("r_frame_rate"),
        "pix_fmt": v0.get("pix_fmt"),
        "bit_rate": v0.get("bit_rate"),
        "tags": video_stream_tags,
    }
    audio_stream_info = {
        "present": bool(audio_streams),
        "stream_count": len(audio_streams),
        "codec": a0.get("codec_name"),
        "codec_long_name": a0.get("codec_long_name"),
        "sample_rate": a0.get("sample_rate"),
        "channels": a0.get("channels"),
        "channel_layout": a0.get("channel_layout"),
        "bit_rate": a0.get("bit_rate"),
        "tags": audio_stream_tags,
    }

    container_tags_present = bool(format_tags or video_stream_tags or audio_stream_tags)

    return {
        "media_type": "video",
        "filename": original_filename or video_path.name,
        "sha256": sha256,
        "file_size_bytes": file_size,
        "container_format": ext.lstrip(".").upper() or str(fmt.get("format_name") or "UNKNOWN").upper(),
        "ffprobe_format_name": fmt.get("format_name"),
        "duration_seconds": float(fmt["duration"]) if fmt.get("duration") else None,
        "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") and str(fmt["bit_rate"]).isdigit() else None,
        "format_tags": format_tags,
        "container_tags_present": container_tags_present,
        "exif_present": False,
        "xmp_present": merged_xmp["xmp_present"],
        "xmp_summary": merged_xmp,
        "png_text_present": False,
        "video_stream": video_stream_info,
        "audio_stream": audio_stream_info,
        "exiftool_used": bool(exiftool_data),
        "searchable_fields": searchable_fields,
    }


def _decode_id3_text_payload(payload: bytes) -> str:
    """Decode an ID3 text frame payload using its leading encoding byte."""
    if not payload:
        return ""
    enc = payload[0]
    body = payload[1:]
    if enc == 0:
        return _clean_text(body.decode("latin-1", errors="replace"), max_len=500)
    if enc == 1:
        return _clean_text(body.decode("utf-16", errors="replace"), max_len=500)
    if enc == 2:
        return _clean_text(body.decode("utf-16-be", errors="replace"), max_len=500)
    if enc == 3:
        return _clean_text(body.decode("utf-8", errors="replace"), max_len=500)
    return _clean_text(payload.decode("utf-8", errors="replace"), max_len=500)


def _parse_id3_tags(file_path: Path) -> Dict[str, str]:
    """Pure-Python parser for ID3v2 (v2.2/2.3/2.4) headers and ID3v1 trailers."""
    tags: Dict[str, str] = {}
    try:
        size = file_path.stat().st_size
        with file_path.open("rb") as fp:
            head = fp.read(min(size, 512 * 1024))
            tail = b""
            if size >= 128:
                fp.seek(size - 128)
                tail = fp.read(128)
    except OSError:
        return tags

    # 1. ID3v2 header
    if len(head) >= 10 and head[:3] == b"ID3":
        ver_major = head[3]
        tag_size = (
            ((head[6] & 0x7F) << 21)
            | ((head[7] & 0x7F) << 14)
            | ((head[8] & 0x7F) << 7)
            | (head[9] & 0x7F)
        )
        end_pos = min(len(head), 10 + tag_size)
        pos = 10
        # Skip optional extended header in v2.3/v2.4
        if (head[5] & 0x40) and pos + 4 <= end_pos:
            if ver_major == 4:
                ext_size = (
                    ((head[pos] & 0x7F) << 21)
                    | ((head[pos + 1] & 0x7F) << 14)
                    | ((head[pos + 2] & 0x7F) << 7)
                    | (head[pos + 3] & 0x7F)
                )
                pos += max(4, ext_size)
            else:
                ext_size = struct.unpack_from(">I", head, pos)[0]
                pos += 4 + ext_size

        if ver_major == 2:
            while pos + 6 <= end_pos:
                fid = head[pos : pos + 3]
                if fid == b"\x00\x00\x00":
                    break
                fsize = int.from_bytes(head[pos + 3 : pos + 6], "big")
                pos += 6
                if fsize <= 0 or pos + fsize > end_pos:
                    break
                fbody = head[pos : pos + fsize]
                pos += fsize
                key = fid.decode("latin-1", errors="replace")
                val = _decode_id3_text_payload(fbody) if key.startswith("T") else _clean_text(fbody, max_len=400)
                if val:
                    tags[f"ID3v2.{key}"] = val
        elif ver_major in (3, 4):
            while pos + 10 <= end_pos:
                fid = head[pos : pos + 4]
                if fid == b"\x00\x00\x00\x00":
                    break
                raw_size = head[pos + 4 : pos + 8]
                if ver_major == 4:
                    fsize = (
                        ((raw_size[0] & 0x7F) << 21)
                        | ((raw_size[1] & 0x7F) << 14)
                        | ((raw_size[2] & 0x7F) << 7)
                        | (raw_size[3] & 0x7F)
                    )
                else:
                    fsize = struct.unpack_from(">I", raw_size, 0)[0]
                pos += 10
                if fsize <= 0 or pos + fsize > end_pos:
                    break
                fbody = head[pos : pos + fsize]
                pos += fsize
                key = fid.decode("latin-1", errors="replace")
                if key == "TXXX" and len(fbody) >= 2:
                    # TXXX: encoding + description + \x00 + value
                    dec = _decode_id3_text_payload(fbody)
                    if dec:
                        tags["ID3v2.TXXX"] = dec
                elif key.startswith("T"):
                    val = _decode_id3_text_payload(fbody)
                    if val:
                        tags[f"ID3v2.{key}"] = val
                elif key == "COMM" and len(fbody) > 4:
                    val = _clean_text(fbody[4:].decode("utf-8", errors="replace"), max_len=500)
                    if val:
                        tags["ID3v2.COMM"] = val
                elif key in ("WXXX", "WOAR", "WOAS", "WPUB", "PRIV"):
                    val = _clean_text(fbody, max_len=400)
                    if val:
                        tags[f"ID3v2.{key}"] = val

    # 2. ID3v1 128-byte trailer
    if len(tail) == 128 and tail[:3] == b"TAG":
        id3v1_slices = {
            "ID3v1.Title": tail[3:33],
            "ID3v1.Artist": tail[33:63],
            "ID3v1.Album": tail[63:93],
            "ID3v1.Year": tail[93:97],
            "ID3v1.Comment": tail[97:127],
        }
        for k, raw_slice in id3v1_slices.items():
            cleaned = _clean_text(raw_slice.decode("latin-1", errors="replace"), max_len=200)
            if cleaned:
                tags[k] = cleaned

    return tags


def _parse_wav_riff_metadata(file_path: Path) -> Dict[str, str]:
    """Pure-Python parser for WAV RIFF INFO, bext (Broadcast Wave), and embedded tags."""
    tags: Dict[str, str] = {}
    try:
        size = file_path.stat().st_size
        if size < 12:
            return tags
        with file_path.open("rb") as fp:
            header = fp.read(12)
            if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return tags
            # Scan RIFF subchunks without reading massive PCM data payloads into memory
            pos = 12
            while pos + 8 <= size:
                fp.seek(pos)
                chunk_hdr = fp.read(8)
                if len(chunk_hdr) < 8:
                    break
                fourcc = chunk_hdr[:4]
                csize = struct.unpack_from("<I", chunk_hdr, 4)[0]
                data_pos = pos + 8
                if fourcc == b"LIST" and csize >= 4 and csize <= 512 * 1024:
                    list_payload = fp.read(csize)
                    if list_payload[:4] == b"INFO":
                        sub_pos = 4
                        while sub_pos + 8 <= len(list_payload):
                            sfcc = list_payload[sub_pos : sub_pos + 4].decode("latin-1", errors="replace")
                            ssize = struct.unpack_from("<I", list_payload, sub_pos + 4)[0]
                            sval = _clean_text(
                                list_payload[sub_pos + 8 : sub_pos + 8 + ssize].decode("utf-8", errors="replace"),
                                max_len=400,
                            )
                            if sval:
                                tags[f"RIFF.INFO.{sfcc}"] = sval
                            sub_pos += 8 + ssize + (ssize % 2)
                elif fourcc == b"bext" and csize >= 288 and csize <= 512 * 1024:
                    bext_data = fp.read(min(csize, 602))
                    desc = _clean_text(bext_data[0:256].decode("latin-1", errors="replace"), max_len=256)
                    orig = _clean_text(bext_data[256:288].decode("latin-1", errors="replace"), max_len=64)
                    if desc:
                        tags["RIFF.bext.Description"] = desc
                    if orig:
                        tags["RIFF.bext.Originator"] = orig
                elif fourcc == b"id3 " and csize <= 512 * 1024:
                    raw_id3 = fp.read(csize)
                    if b"ID3" in raw_id3[:8]:
                        cleaned = _clean_text(raw_id3.decode("latin-1", errors="ignore"), max_len=400)
                        if cleaned:
                            tags["RIFF.id3"] = cleaned
                step = 8 + csize + (csize % 2)
                if step <= 8:
                    break
                pos = data_pos + csize + (csize % 2)
    except OSError:
        return tags
    return tags


def _parse_vorbis_comment_block(block: bytes) -> Dict[str, str]:
    """Parse standard Vorbis comment block (vendor string + KEY=VALUE pairs)."""
    out: Dict[str, str] = {}
    if len(block) < 8:
        return out
    pos = 0
    vendor_len = struct.unpack_from("<I", block, pos)[0]
    pos += 4
    if pos + vendor_len + 4 > len(block):
        return out
    vendor = _clean_text(block[pos : pos + vendor_len].decode("utf-8", errors="replace"), max_len=200)
    if vendor:
        out["Vorbis.Vendor"] = vendor
    pos += vendor_len
    count = struct.unpack_from("<I", block, pos)[0]
    pos += 4
    for _ in range(min(count, 128)):
        if pos + 4 > len(block):
            break
        clen = struct.unpack_from("<I", block, pos)[0]
        pos += 4
        if clen == 0 or pos + clen > len(block):
            break
        entry = block[pos : pos + clen].decode("utf-8", errors="replace")
        pos += clen
        if "=" in entry:
            k, v = entry.split("=", 1)
            ck = k.strip().upper()
            cv = _clean_text(v, max_len=400)
            if ck and cv:
                out[f"Vorbis.{ck}"] = cv
    return out


def _parse_flac_vorbis_comments(file_path: Path) -> Dict[str, str]:
    """Pure-Python parser for FLAC VORBIS_COMMENT metadata blocks."""
    tags: Dict[str, str] = {}
    try:
        with file_path.open("rb") as fp:
            magic = fp.read(4)
            if magic != b"fLaC":
                return tags
            for _ in range(32):
                hdr = fp.read(4)
                if len(hdr) < 4:
                    break
                is_last = bool(hdr[0] & 0x80)
                block_type = hdr[0] & 0x7F
                blen = int.from_bytes(hdr[1:4], "big")
                if block_type == 4 and blen <= 512 * 1024:
                    block = fp.read(blen)
                    tags.update(_parse_vorbis_comment_block(block))
                else:
                    fp.seek(blen, 1)
                if is_last:
                    break
    except OSError:
        return tags
    return tags


def _parse_ogg_vorbis_comments(file_path: Path) -> Dict[str, str]:
    """Pure-Python scan of Ogg header packets for Vorbis or Opus comment tags."""
    tags: Dict[str, str] = {}
    try:
        with file_path.open("rb") as fp:
            head = fp.read(256 * 1024)
    except OSError:
        return tags

    if not head.startswith(b"OggS"):
        return tags
    v_idx = head.find(b"\x03vorbis")
    if v_idx != -1:
        tags.update(_parse_vorbis_comment_block(head[v_idx + 7 :]))
    o_idx = head.find(b"OpusTags")
    if o_idx != -1:
        tags.update(_parse_vorbis_comment_block(head[o_idx + 8 :]))
    return tags


def _parse_mutagen_audio_optional(file_path: Path) -> Dict[str, str]:
    """Use optional `mutagen` library when installed to extract normalized ID3/MP4/FLAC/OGG tags."""
    try:
        import mutagen  # type: ignore[import-not-found]
    except ImportError:
        return {}

    out: Dict[str, str] = {}
    try:
        mf = mutagen.File(str(file_path), easy=False)
        if mf is None or not getattr(mf, "tags", None):
            return out
        for k, v in mf.tags.items():
            key_str = _clean_text(k, max_len=120)
            if not key_str:
                continue
            if isinstance(v, (list, tuple)):
                val_str = "; ".join(_clean_text(x, max_len=200) for x in v if x is not None)
            elif hasattr(v, "text"):
                val_str = "; ".join(_clean_text(x, max_len=200) for x in (v.text or []))
            else:
                val_str = _clean_text(v, max_len=350)
            if val_str:
                out[key_str] = val_str
    except Exception:
        return out
    return out


def extract_audio_metadata_attribution(
    audio_path: Path,
    original_filename: Optional[str] = None,
    ffprobe_output: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract ID3, RIFF, Vorbis/FLAC/OGG, MP4/M4A, FFprobe stream, XMP, and SHA-256 metadata."""
    sha256 = compute_sha256_file(audio_path)
    file_size = audio_path.stat().st_size
    ext = Path(original_filename or audio_path.name).suffix.lower() or audio_path.suffix.lower()

    probe = ffprobe_output if ffprobe_output is not None else _run_ffprobe_full(audio_path)
    fmt = probe.get("format") or {}
    streams = probe.get("streams") or []
    audio_streams = [s for s in streams if str(s.get("codec_type", "")).lower() == "audio"]
    a0 = audio_streams[0] if audio_streams else {}

    format_tags = {
        str(k): _clean_text(v, max_len=500)
        for k, v in (fmt.get("tags") or {}).items()
        if v is not None and str(v).strip()
    }
    audio_stream_tags = {
        str(k): _clean_text(v, max_len=300)
        for k, v in (a0.get("tags") or {}).items()
        if v is not None and str(v).strip()
    }

    id3_tags = _parse_id3_tags(audio_path)
    riff_tags = _parse_wav_riff_metadata(audio_path)
    vorbis_tags: Dict[str, str] = {}
    vorbis_tags.update(_parse_flac_vorbis_comments(audio_path))
    vorbis_tags.update(_parse_ogg_vorbis_comments(audio_path))
    mutagen_tags = _parse_mutagen_audio_optional(audio_path) if ffprobe_output is None else {}

    xmp_packets = _extract_embedded_xmp_from_file(audio_path)
    merged_xmp: Dict[str, Any] = {
        "xmp_present": len(xmp_packets) > 0,
        "creator_tools": [],
        "software_agents": [],
        "digital_source_types": [],
        "credits": [],
        "descriptions": [],
        "creators": [],
        "history_actions": [],
        "other_fields": {},
    }
    for pkt in xmp_packets:
        parsed_pkt = _parse_xmp_xml(pkt)
        for list_key in (
            "creator_tools",
            "software_agents",
            "digital_source_types",
            "credits",
            "descriptions",
            "creators",
            "history_actions",
        ):
            for item in parsed_pkt.get(list_key, []):
                if item not in merged_xmp[list_key]:
                    merged_xmp[list_key].append(item)
        merged_xmp["other_fields"].update(parsed_pkt.get("other_fields", {}))

    exiftool_data = _run_exiftool_optional(audio_path) if ffprobe_output is None else {}

    searchable_fields: Dict[str, str] = {}
    for k, v in format_tags.items():
        searchable_fields[f"audio.format.{k}"] = v
    for k, v in audio_stream_tags.items():
        searchable_fields[f"audio.stream.{k}"] = v
    for k, v in id3_tags.items():
        searchable_fields[f"audio.id3.{k}"] = v
    for k, v in riff_tags.items():
        searchable_fields[f"audio.riff.{k}"] = v
    for k, v in vorbis_tags.items():
        searchable_fields[f"audio.vorbis.{k}"] = v
    for k, v in mutagen_tags.items():
        searchable_fields[f"audio.mutagen.{k}"] = v
    for idx, val in enumerate(merged_xmp["creator_tools"]):
        searchable_fields[f"xmp.CreatorTool[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["software_agents"]):
        searchable_fields[f"xmp.SoftwareAgent[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["digital_source_types"]):
        searchable_fields[f"xmp.DigitalSourceType[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["credits"]):
        searchable_fields[f"xmp.Credit[{idx}]"] = val
    for idx, val in enumerate(merged_xmp["descriptions"]):
        searchable_fields[f"xmp.Description[{idx}]"] = val
    for k, v in merged_xmp["other_fields"].items():
        searchable_fields[f"xmp.{k}"] = str(v)
    for k, v in exiftool_data.items():
        if isinstance(v, str) and v.strip():
            searchable_fields[f"exiftool.{k}"] = v.strip()

    audio_stream_info = {
        "present": bool(audio_streams) or ext in {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"},
        "stream_count": len(audio_streams),
        "codec": a0.get("codec_name"),
        "codec_long_name": a0.get("codec_long_name"),
        "sample_rate": a0.get("sample_rate"),
        "channels": a0.get("channels"),
        "channel_layout": a0.get("channel_layout"),
        "bit_rate": a0.get("bit_rate"),
        "tags": audio_stream_tags,
    }

    container_tags_present = bool(
        format_tags or audio_stream_tags or id3_tags or riff_tags or vorbis_tags or mutagen_tags
    )

    return {
        "media_type": "audio",
        "filename": original_filename or audio_path.name,
        "sha256": sha256,
        "file_size_bytes": file_size,
        "container_format": ext.lstrip(".").upper() or str(fmt.get("format_name") or "UNKNOWN").upper(),
        "ffprobe_format_name": fmt.get("format_name"),
        "duration_seconds": float(fmt["duration"]) if fmt.get("duration") else None,
        "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") and str(fmt["bit_rate"]).isdigit() else None,
        "format_tags": format_tags,
        "id3_tags": id3_tags,
        "riff_tags": riff_tags,
        "vorbis_tags": vorbis_tags,
        "mutagen_tags": mutagen_tags,
        "container_tags_present": container_tags_present,
        "id3_present": len(id3_tags) > 0,
        "exif_present": False,
        "xmp_present": merged_xmp["xmp_present"],
        "xmp_summary": merged_xmp,
        "png_text_present": False,
        "audio_stream": audio_stream_info,
        "exiftool_used": bool(exiftool_data),
        "searchable_fields": searchable_fields,
    }


def extract_media_metadata(
    media_type: str,
    raw_bytes: Optional[bytes] = None,
    filename: Optional[str] = None,
    file_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Unified dispatcher for metadata extraction across Image, Video, and Audio."""
    kind = media_type.strip().lower()
    if kind == "image":
        data = raw_bytes if raw_bytes is not None else (file_path.read_bytes() if file_path else b"")
        return extract_image_metadata(data, filename=filename, file_path=file_path)
    if kind == "video":
        if file_path is None:
            raise ValueError("file_path is required for video metadata extraction.")
        return extract_video_metadata_attribution(file_path=file_path, original_filename=filename)
    if kind == "audio":
        if file_path is None:
            raise ValueError("file_path is required for audio metadata extraction.")
        return extract_audio_metadata_attribution(file_path=file_path, original_filename=filename)
    raise ValueError(f"Unsupported media_type='{kind}' for metadata extraction.")

