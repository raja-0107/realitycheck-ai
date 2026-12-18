"""Phase 9: Attribution Investigation PDF Report Generator.

Produces structured, evidence-first ReportLab PDF reports for Image, Video, and Audio
Media Origin & Tool Attribution investigations without fabricating scores or guessing
UNKNOWN tools.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

logger = logging.getLogger(__name__)

ATTRIBUTION_DISCLAIMER = (
    "This Media Origin & Tool Attribution report summarizes automated model outputs, "
    "extracted file metadata, container inspection, and C2PA Content Credentials verification. "
    "Self-declared metadata (EXIF, XMP, ID3, PNG text, or container tags) is not independently "
    "cryptographically verified and cannot prove editing intent on its own. Automated scores "
    "are investigative indicators only, never standalone legal or forensic proof."
)


class AttributionReportError(RuntimeError):
    """Raised when an Attribution PDF report cannot be generated."""


def _safe_str(val: Any, fallback: str = "N/A") -> str:
    if val is None or val == "":
        return fallback
    return str(val)


def _format_bytes(size: Any) -> str:
    try:
        n = int(size)
    except (TypeError, ValueError):
        return "N/A"
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def _flatten_kv(obj: Any, prefix: str = "", max_items: int = 30) -> List[Tuple[str, str]]:
    if not isinstance(obj, dict):
        return []
    rows: List[Tuple[str, str]] = []
    for key, value in obj.items():
        if len(rows) >= max_items:
            break
        if value is None or value == "" or value == {}:
            continue
        label = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(_flatten_kv(value, prefix=label, max_items=max_items - len(rows)))
        elif isinstance(value, list):
            if value:
                rows.append((label, ", ".join(str(v) for v in value[:10])[:240]))
        else:
            rows.append((label, str(value)[:240]))
    return rows


def build_attribution_report_data(attribution_result: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an attribution payload into ordered sections for PDF rendering and audit tests."""
    if not isinstance(attribution_result, dict) or not attribution_result.get("investigation_id"):
        raise AttributionReportError("Valid attribution_result with 'investigation_id' is required.")

    inv_id = str(attribution_result["investigation_id"])
    media_type = str(attribution_result.get("media_type") or "image").lower()
    file_info = attribution_result.get("file_information") or {}
    cls_info = attribution_result.get("media_classification") or {}
    ai_attr = attribution_result.get("ai_generation_attribution") or {}
    ed_attr = attribution_result.get("editing_application_attribution") or {}
    c2pa = attribution_result.get("c2pa_verification") or {}
    prov = attribution_result.get("provenance_analysis") or {}
    meta = attribution_result.get("metadata_investigation") or {}
    corr = attribution_result.get("evidence_correlation") or {}
    explanation_payload = (
        attribution_result.get("groq_attribution_explanation")
        or attribution_result.get("gemini_attribution_explanation")
        or {}
    )

    overview_rows: List[Tuple[str, str]] = [
        ("Investigation ID", inv_id),
        ("Media Type", media_type.upper()),
        ("Filename", _safe_str(file_info.get("filename"))),
        ("File Size", _format_bytes(file_info.get("file_size_bytes"))),
        (
            "Container / Format",
            _safe_str(
                meta.get("container_format")
                or file_info.get("format")
                or file_info.get("video_format")
                or file_info.get("audio_format")
            ),
        ),
        ("SHA-256 Digest", _safe_str(attribution_result.get("sha256"))),
        ("Generated At", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")),
    ]

    classification_rows: List[Tuple[str, str]] = [
        ("Media Classification", _safe_str(cls_info.get("classification"))),
        ("Classification Basis", _safe_str(cls_info.get("basis"))),
    ]
    if media_type == "image":
        ai_pred = cls_info.get("ai_model_prediction")
        ai_conf = cls_info.get("ai_model_confidence")
        man_pred = cls_info.get("manipulation_model_prediction")
        man_conf = cls_info.get("manipulation_model_confidence")
        classification_rows.append(
            (
                "AI Detection Score",
                f"{ai_pred} ({float(ai_conf):.2%})" if ai_pred and ai_conf is not None else "Unavailable",
            )
        )
        classification_rows.append(
            (
                "Manipulation Score",
                f"{man_pred} ({float(man_conf):.2%})" if man_pred and man_conf is not None else "Unavailable",
            )
        )
    elif media_type == "video":
        classification_rows.append(("Frames Analyzed", str(cls_info.get("frames_analyzed", 0))))
        classification_rows.append(("AI-Flagged Frames", str(cls_info.get("ai_flagged_frames", 0))))
        classification_rows.append(
            ("Manipulated Frames", str(cls_info.get("manipulation_flagged_frames", 0)))
        )
    elif media_type == "audio":
        sa_pred = cls_info.get("synthetic_audio_prediction")
        sp_pred = cls_info.get("synthetic_speech_prediction")
        classification_rows.append(("Synthetic Audio Model", _safe_str(sa_pred, "Unavailable")))
        classification_rows.append(("Synthetic Speech Model", _safe_str(sp_pred, "Unavailable")))
        classification_rows.append(
            (
                "Elevated Segments",
                f"{cls_info.get('elevated_segments_count', 0)} / {cls_info.get('total_segments_count', 0)}",
            )
        )

    ai_tool_rows: List[Tuple[str, str]] = [
        ("Identified AI Tool", _safe_str(ai_attr.get("tool"), "Unknown")),
        ("Attribution Status", _safe_str(ai_attr.get("status"), "UNKNOWN")),
        ("Summary", _safe_str(ai_attr.get("summary"))),
        (
            "Evidence Basis",
            _safe_str((corr.get("generation_tool_attribution") or {}).get("confidence_basis")),
        ),
    ]

    editor_rows: List[Tuple[str, str]] = [
        ("Identified Editing App", _safe_str(ed_attr.get("application"), "Unknown")),
        ("Attribution Status", _safe_str(ed_attr.get("status"), "UNKNOWN")),
        ("Summary", _safe_str(ed_attr.get("summary"))),
        ("Caveat", _safe_str(ed_attr.get("caveat"), "Metadata indicates software history only.")),
        (
            "Evidence Basis",
            _safe_str((corr.get("editing_application_attribution") or {}).get("confidence_basis")),
        ),
    ]

    c2pa_rows: List[Tuple[str, str]] = [
        ("C2PA Status", _safe_str(c2pa.get("status"), "NOT_FOUND")),
        ("Provenance Status", _safe_str(prov.get("provenance_status"), "NONE")),
        ("Manifest Present", "Yes" if c2pa.get("c2pa_present") else "No"),
        ("Cryptographically Verified", "Yes" if c2pa.get("verified") else "No"),
        ("Claim Generator", _safe_str(c2pa.get("claim_generator"), "None recorded")),
        ("Signing Issuer", _safe_str(c2pa.get("signing_issuer"), "None recorded")),
        ("DigitalSourceType", _safe_str(meta.get("digital_source_type") or c2pa.get("digital_source_type"), "None")),
        ("Summary", _safe_str(c2pa.get("summary"))),
    ]

    metadata_rows: List[Tuple[str, str]] = [
        ("EXIF Present", "Yes" if meta.get("exif_present") else "No"),
        ("XMP Present", "Yes" if meta.get("xmp_present") else "No"),
        ("ExifTool Used", "Yes" if meta.get("exiftool_used") else "No (Pure-Python parsers)"),
    ]
    if media_type == "image":
        metadata_rows.append(("PNG Text Chunks", "Present" if meta.get("png_text_present") else "None"))
        metadata_rows.append(("IPTC Present", "Yes" if meta.get("iptc_present") else "No"))
        metadata_rows.extend(_flatten_kv(meta.get("exif_fields"), prefix="EXIF", max_items=15))
        metadata_rows.extend(_flatten_kv(meta.get("xmp_summary"), prefix="XMP", max_items=10))
        metadata_rows.extend(_flatten_kv(meta.get("png_text_chunks"), prefix="PNG", max_items=10))
    elif media_type == "video":
        metadata_rows.extend(_flatten_kv(meta.get("video_stream"), prefix="VideoStream", max_items=10))
        metadata_rows.extend(_flatten_kv(meta.get("audio_stream"), prefix="AudioStream", max_items=10))
        metadata_rows.extend(_flatten_kv(meta.get("format_tags"), prefix="ContainerTag", max_items=15))
        metadata_rows.extend(_flatten_kv(meta.get("xmp_summary"), prefix="XMP", max_items=10))
    elif media_type == "audio":
        metadata_rows.append(("ID3 Tags Present", "Yes" if meta.get("id3_present") else "No"))
        metadata_rows.extend(_flatten_kv(meta.get("audio_stream"), prefix="AudioStream", max_items=10))
        metadata_rows.extend(_flatten_kv(meta.get("id3_tags"), prefix="ID3", max_items=12))
        metadata_rows.extend(_flatten_kv(meta.get("riff_tags"), prefix="RIFF", max_items=8))
        metadata_rows.extend(_flatten_kv(meta.get("vorbis_tags"), prefix="Vorbis", max_items=8))
        metadata_rows.extend(_flatten_kv(meta.get("format_tags"), prefix="ContainerTag", max_items=10))

    forensic_findings = [str(f) for f in (attribution_result.get("forensic_findings") or [])]
    cross_signal_notes = [str(n) for n in (corr.get("cross_signal_notes") or [])]
    caveats = list(
        dict.fromkeys(
            [str(c) for c in (prov.get("caveats") or [])]
            + ([str(cls_info["proposed_audio_model_module"])] if cls_info.get("proposed_audio_model_module") else [])
        )
    )

    return {
        "investigation_id": inv_id,
        "media_type": media_type,
        "overview_rows": overview_rows,
        "classification_rows": classification_rows,
        "ai_tool_rows": ai_tool_rows,
        "ai_tool_evidence": [str(e) for e in (ai_attr.get("evidence") or [])],
        "editor_rows": editor_rows,
        "editor_evidence": [str(e) for e in (ed_attr.get("evidence") or [])],
        "c2pa_rows": c2pa_rows,
        "c2pa_errors": [str(e) for e in (c2pa.get("validation_errors") or [])],
        "metadata_rows": metadata_rows,
        "forensic_findings": forensic_findings,
        "cross_signal_notes": cross_signal_notes,
        "explanation": (
            explanation_payload
            if isinstance(explanation_payload, dict) and explanation_payload.get("status") == "completed"
            else None
        ),
        "caveats": caveats,
        "disclaimer": ATTRIBUTION_DISCLAIMER,
    }


def generate_attribution_pdf(
    attribution_result: Dict[str, Any],
    output_pdf_path: Path,
) -> Path:
    """Render a multi-section Attribution Investigation PDF via ReportLab."""
    data = build_attribution_report_data(attribution_result)
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise AttributionReportError(
            "ReportLab is required to generate attribution PDF reports."
        ) from exc

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    primary_purple = colors.HexColor("#6D28D9")
    light_purple = colors.HexColor("#F5F3FF")
    border_slate = colors.HexColor("#E2E8F0")
    dark_text = colors.HexColor("#0F172A")
    muted_text = colors.HexColor("#475569")

    base = getSampleStyleSheet()
    styles = {
        "brand": ParagraphStyle(
            "AttrBrand",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=primary_purple,
            spaceAfter=4,
        ),
        "title": ParagraphStyle(
            "AttrTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            textColor=dark_text,
            alignment=0,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "AttrSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=muted_text,
            spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "AttrH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=primary_purple,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "AttrBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=dark_text,
            spaceAfter=4,
        ),
        "muted": ParagraphStyle(
            "AttrMuted",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=muted_text,
            spaceAfter=3,
        ),
    }

    def _make_kv(rows: List[Tuple[str, str]]) -> Table:
        table_data = [
            [
                Paragraph(f"<b>{escape(k)}</b>", styles["body"]),
                Paragraph(escape(v), styles["body"]),
            ]
            for k, v in rows
        ]
        tbl = Table(table_data, colWidths=[2.1 * inch, 4.6 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), light_purple),
                    ("BACKGROUND", (1, 0), (1, -1), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, border_slate),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    story: List[Any] = [
        Paragraph("REALITYCHECK AI · MEDIA ORIGIN &amp; TOOL ATTRIBUTION", styles["brand"]),
        Paragraph("Media Origin &amp; Tool Attribution Report", styles["title"]),
        Paragraph(
            "Evidence-based analysis separating media authenticity classification, AI generation tool attribution, editing application metadata, and C2PA provenance.",
            styles["subtitle"],
        ),
        _make_kv(data["overview_rows"]),
        Paragraph("1. Media Authenticity Classification (ML &amp; Forensics Preserved)", styles["h2"]),
        _make_kv(data["classification_rows"]),
        Paragraph("2. AI Generation Tool Attribution", styles["h2"]),
        _make_kv(data["ai_tool_rows"]),
    ]

    for ev in data["ai_tool_evidence"]:
        story.append(Paragraph(f"• {escape(ev)}", styles["muted"]))

    story.append(Paragraph("3. Editing Application Attribution", styles["h2"]))
    story.append(_make_kv(data["editor_rows"]))
    for ev in data["editor_evidence"]:
        story.append(Paragraph(f"• {escape(ev)}", styles["muted"]))

    story.append(Paragraph("4. Provenance &amp; C2PA Content Credentials", styles["h2"]))
    story.append(_make_kv(data["c2pa_rows"]))
    for err in data["c2pa_errors"]:
        story.append(Paragraph(f"• Validation Error: {escape(err)}", styles["muted"]))

    story.append(Paragraph("5. Extracted Metadata &amp; Stream Summary", styles["h2"]))
    story.append(_make_kv(data["metadata_rows"]))

    story.append(Paragraph("6. Forensic &amp; Correlation Notes", styles["h2"]))
    for finding in data["forensic_findings"]:
        story.append(Paragraph(f"• {escape(finding)}", styles["muted"]))
    for note in data["cross_signal_notes"]:
        story.append(Paragraph(f"• Correlation: {escape(note)}", styles["muted"]))

    if data["explanation"]:
        expl = data["explanation"]
        story.append(Paragraph("7. Plain-English Origin Explanation (Groq AI)", styles["h2"]))
        expl_rows: List[Tuple[str, str]] = [
            ("Overall Assessment", _safe_str(expl.get("overall_assessment"))),
            ("Origin Explanation", _safe_str(expl.get("origin_attribution_explanation"))),
            ("Editing Tool Explanation", _safe_str(expl.get("editing_tool_explanation"))),
            ("Provenance & C2PA", _safe_str(expl.get("provenance_and_c2pa_explanation"))),
        ]
        story.append(_make_kv(expl_rows))

    story.append(Paragraph("8. Limitations &amp; Mandatory Disclaimer", styles["h2"]))
    for cav in data["caveats"]:
        story.append(Paragraph(f"• {escape(cav)}", styles["muted"]))
    story.append(Spacer(1, 6))
    disclaimer_box = Table(
        [[Paragraph(escape(data["disclaimer"]), styles["body"])]],
        colWidths=[6.7 * inch],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), light_purple),
                ("BOX", (0, 0), (-1, -1), 0.75, primary_purple),
                ("PADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(disclaimer_box)

    try:
        doc = SimpleDocTemplate(
            str(output_pdf_path),
            pagesize=A4,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            topMargin=0.7 * inch,
            bottomMargin=0.7 * inch,
            title=f"REALITYCHECK AI Attribution - {data['investigation_id']}",
            author="REALITYCHECK AI",
        )
        doc.build(story)
    except Exception as exc:
        logger.exception("Attribution PDF build failed for %s", data["investigation_id"])
        raise AttributionReportError(
            f"Failed to generate Attribution PDF report ({type(exc).__name__})."
        ) from exc

    return output_pdf_path
