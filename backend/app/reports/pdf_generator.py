"""Phase 9: Structured 9-section PDF Investigation Report generator using ReportLab."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.utils.file_validation import FileValidationError, validate_safe_subpath

logger = logging.getLogger(__name__)

PRIMARY_PURPLE = colors.HexColor("#6D28D9")
LIGHT_PURPLE = colors.HexColor("#F5F3FF")
BORDER_SLATE = colors.HexColor("#E2E8F0")
DARK_TEXT = colors.HexColor("#0F172A")
MUTED_TEXT = colors.HexColor("#475569")

MANDATORY_DISCLAIMER = (
    "This report contains automated model predictions and digital forensic indicators. "
    "It does not constitute definitive proof of authenticity or manipulation. "
    "Results should be interpreted with appropriate technical context and, where necessary, "
    "independent expert review."
)


class PDFGenerationError(RuntimeError):
    """Raised when PDF investigation report generation fails."""


def _safe_text(value: Any, fallback: str = "N/A") -> str:
    if value is None or value == "":
        return escape(fallback)
    return escape(str(value))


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


def _format_conf(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def _build_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "brand": ParagraphStyle(
            "RCBrand",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=12,
            textColor=PRIMARY_PURPLE,
            spaceAfter=6,
        ),
        "cover_title": ParagraphStyle(
            "RCCoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=28,
            textColor=DARK_TEXT,
            alignment=0,
            spaceAfter=8,
        ),
        "subtitle": ParagraphStyle(
            "RCSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            textColor=MUTED_TEXT,
            spaceAfter=16,
        ),
        "h2": ParagraphStyle(
            "RCH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=18,
            textColor=PRIMARY_PURPLE,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "RCBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=DARK_TEXT,
            spaceAfter=5,
        ),
        "muted": ParagraphStyle(
            "RCMuted",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=MUTED_TEXT,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "RCCaption",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=DARK_TEXT,
            spaceAfter=2,
        ),
    }


def _kv_table(rows: List[Tuple[str, str]], styles: Dict[str, ParagraphStyle]) -> Table:
    table_data = [
        [
            Paragraph(f"<b>{escape(k)}</b>", styles["body"]),
            Paragraph(_safe_text(v), styles["body"]),
        ]
        for k, v in rows
    ]
    tbl = Table(table_data, colWidths=[2.1 * inch, 4.6 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_PURPLE),
                ("BACKGROUND", (1, 0), (1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _resolve_artifact_image(
    artifact_dir: Optional[Path],
    rel_path: Optional[str],
    max_width: float = 2.9 * inch,
    max_height: float = 2.0 * inch,
) -> Optional[RLImage]:
    if artifact_dir is None or not rel_path:
        return None
    try:
        candidate = validate_safe_subpath(artifact_dir, artifact_dir / rel_path)
        if not candidate.is_file():
            return None
        from PIL import Image as PILImage

        with PILImage.open(candidate) as pil_img:
            w, h = pil_img.size
        if w <= 0 or h <= 0:
            return None
        scale = min(max_width / float(w), max_height / float(h), 1.0)
        return RLImage(str(candidate), width=w * scale, height=h * scale)
    except (FileValidationError, Exception):
        return None


def generate_investigation_pdf(
    analysis_result: Dict[str, Any],
    output_pdf_path: Path,
    artifact_dir: Optional[Path] = None,
) -> Path:
    """Generate a structured 9-section ReportLab PDF investigation report."""
    if not analysis_result or "analysis_id" not in analysis_result:
        raise PDFGenerationError("Valid analysis_result with analysis_id is required.")

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()
    story: List[Any] = []

    analysis_id = str(analysis_result.get("analysis_id", "unknown"))
    media_type = str(analysis_result.get("media_type", "image")).lower()
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Section 1: Report Cover
    story.append(Paragraph("REALITYCHECK AI · DIGITAL MEDIA INVESTIGATION", styles["brand"]))
    story.append(Paragraph("Authenticity &amp; Forensic Investigation Report", styles["cover_title"]))
    story.append(
        Paragraph(
            "Automated deep-learning predictions, digital image forensics, explainability evidence, and uncertainty-aware assessment.",
            styles["subtitle"],
        )
    )
    origin_attr = analysis_result.get("origin_attribution") or {}
    cover_rows: List[Tuple[str, str]] = [
        ("Report ID / Analysis ID", analysis_id),
        ("Media Type", media_type.upper()),
        ("Generation Date", generated_at),
        (
            "Overall Assessment",
            (analysis_result.get("overall_assessment") or {}).get("label", "N/A"),
        ),
    ]
    if origin_attr:
        cover_rows.append(
            (
                "Predicted Origin / App",
                f"{origin_attr.get('primary_application', 'N/A')} ({origin_attr.get('primary_status', 'N/A')})",
            )
        )
    story.append(_kv_table(cover_rows, styles))
    story.append(Spacer(1, 14))

    # Section 2: Media Information
    story.append(Paragraph("Section 2. Media Information", styles["h2"]))
    if media_type == "video":
        vid_info = analysis_result.get("video_information") or {}
        media_rows = [
            ("Filename", str(vid_info.get("filename", "N/A"))),
            ("Media Type", "Video"),
            ("Format / Codec", f"{vid_info.get('video_format', 'N/A')} ({vid_info.get('codec') or 'unknown'})"),
            ("File Size", _format_bytes(vid_info.get("file_size_bytes"))),
            ("Duration", f"{vid_info.get('duration_seconds', 0)} s"),
            ("Resolution & FPS", f"{vid_info.get('resolution', 'N/A')} @ {vid_info.get('fps', 0)} fps"),
            ("Total Frame Count", str(vid_info.get("total_frames", "N/A"))),
        ]
    elif media_type == "audio":
        aud_info = analysis_result.get("audio_metadata") or {}
        file_info = analysis_result.get("file_information") or {}
        media_rows = [
            ("Filename", str(aud_info.get("filename") or file_info.get("filename") or "N/A")),
            ("Media Type", "Audio"),
            ("Format / Codec", f"{aud_info.get('audio_format') or file_info.get('format') or 'N/A'} ({aud_info.get('codec') or 'unknown'})"),
            ("File Size", _format_bytes(aud_info.get("file_size_bytes") or file_info.get("file_size_bytes"))),
            ("Duration", f"{aud_info.get('duration_seconds', 0)} s"),
            ("Sample Rate & Channels", f"{aud_info.get('sample_rate', 'N/A')} Hz / {aud_info.get('channels', 'N/A')} ch"),
        ]
    else:
        file_info = analysis_result.get("file_information") or {}
        media_rows = [
            ("Filename", str(file_info.get("filename", "N/A"))),
            ("Media Type", "Image"),
            ("Format", str(file_info.get("format", "N/A"))),
            ("File Size", _format_bytes(file_info.get("file_size_bytes"))),
            ("Dimensions", f"{file_info.get('width', '?')} x {file_info.get('height', '?')} px"),
        ]
    story.append(_kv_table(media_rows, styles))

    if media_type == "audio":
        syn_det = analysis_result.get("synthetic_audio_detection") or {}
        spectral = analysis_result.get("spectral_features") or {}
        aud_noise = analysis_result.get("noise_analysis") or {}
        aud_vis = analysis_result.get("visualizations") or {}
        aud_segments = analysis_result.get("segments") or []

        story.append(Paragraph("Section 3. Synthetic Audio Detection", styles["h2"]))
        story.append(
            _kv_table(
                [
                    ("Model", str(syn_det.get("model", "Synthetic Audio Detector"))),
                    ("Status", str(syn_det.get("status", "unavailable"))),
                    ("Predicted Class", str(syn_det.get("predicted_class") or "Unavailable")),
                    ("Confidence", _format_conf(syn_det.get("confidence"))),
                    ("Notes", str(syn_det.get("reason") or "Automated audio classifier check.")),
                ],
                styles,
            )
        )

        story.append(Paragraph("Section 4. Acoustic &amp; Spectral Analysis", styles["h2"]))
        centroid = (spectral.get("spectral_centroid_hz") or {}).get("mean", "N/A")
        bandwidth = (spectral.get("spectral_bandwidth_hz") or {}).get("mean", "N/A")
        rolloff = (spectral.get("spectral_rolloff_hz") or {}).get("mean", "N/A")
        flatness = (spectral.get("spectral_flatness") or {}).get("mean", "N/A")
        zcr = (spectral.get("zero_crossing_rate") or {}).get("mean", "N/A")
        story.append(
            _kv_table(
                [
                    ("Noise Floor", f"{aud_noise.get('noise_floor_dbfs', 'N/A')} dBFS"),
                    ("Estimated SNR", f"{aud_noise.get('snr_estimate_db', 'N/A')} dB"),
                    ("Clipping Ratio", f"{aud_noise.get('clipping_ratio', 0)}"),
                    ("Dynamic Range", f"{aud_noise.get('dynamic_range_db', 'N/A')} dB"),
                    ("Signal Indicator", str(aud_noise.get("indicator_level", "N/A"))),
                    ("Spectral Centroid (Mean)", f"{centroid} Hz"),
                    ("Bandwidth / Rolloff", f"{bandwidth} Hz / {rolloff} Hz"),
                    ("Flatness / ZCR", f"{flatness} / {zcr}"),
                    ("MFCC Coefficients", f"{spectral.get('n_mfcc', 13)} bands extracted"),
                ],
                styles,
            )
        )

        story.append(Paragraph("Section 5. Audio Visualizations", styles["h2"]))
        aud_slots = [
            ("Waveform Visualization", aud_vis.get("waveform_path")),
            ("STFT Spectrogram", aud_vis.get("spectrogram_path")),
            ("Mel Spectrogram", aud_vis.get("mel_spectrogram_path")),
            ("MFCC Features", aud_vis.get("mfcc_path")),
        ]
        rendered_aud: List[Any] = []
        for title, rel_path in aud_slots:
            rl_img = _resolve_artifact_image(artifact_dir, rel_path)
            if rl_img is not None:
                rendered_aud.append([Paragraph(escape(title), styles["caption"]), rl_img])
        if rendered_aud:
            aud_rows: List[List[Any]] = []
            for i in range(0, len(rendered_aud), 2):
                left = rendered_aud[i]
                right = rendered_aud[i + 1] if i + 1 < len(rendered_aud) else [Paragraph("", styles["muted"])]
                aud_rows.append([left, right])
            aud_grid = Table(aud_rows, colWidths=[3.35 * inch, 3.35 * inch])
            aud_grid.setStyle(
                TableStyle(
                    [
                        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(aud_grid)
        else:
            story.append(Paragraph("No acoustic visualization artifacts were available to embed.", styles["muted"]))

        story.append(Paragraph("Section 6 &amp; 7. Timestamped Audio Segmentation", styles["h2"]))
        if aud_segments:
            seg_rows: List[List[Any]] = [
                [
                    Paragraph("<b>Seg #</b>", styles["caption"]),
                    Paragraph("<b>Window</b>", styles["caption"]),
                    Paragraph("<b>RMS (dBFS)</b>", styles["caption"]),
                    Paragraph("<b>Centroid (Hz)</b>", styles["caption"]),
                    Paragraph("<b>Indicator</b>", styles["caption"]),
                ]
            ]
            for seg in aud_segments[:30]:
                seg_rows.append(
                    [
                        Paragraph(_safe_text(seg.get("segment_index")), styles["muted"]),
                        Paragraph(f"{seg.get('start_seconds')}s - {seg.get('end_seconds')}s", styles["muted"]),
                        Paragraph(_safe_text(seg.get("rms_dbfs")), styles["muted"]),
                        Paragraph(_safe_text(seg.get("spectral_centroid_mean_hz")), styles["muted"]),
                        Paragraph(_safe_text(seg.get("indicator")), styles["muted"]),
                    ]
                )
            seg_table = Table(seg_rows, colWidths=[0.8 * inch, 1.8 * inch, 1.3 * inch, 1.4 * inch, 1.4 * inch])
            seg_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), LIGHT_PURPLE),
                        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("PADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(seg_table)
        else:
            story.append(Paragraph("No audio segments recorded.", styles["muted"]))

    else:
        # Section 3 & 4: AI & Manipulation Detection (image level or video representative summary)
        if media_type == "image":
            ai_det = analysis_result.get("ai_detection") or {}
            manip_det = analysis_result.get("manipulation_detection") or {}
            forensics = analysis_result.get("forensic_analysis") or {}
            xai = analysis_result.get("explainability") or {}
        else:
            # For videos, summarize across analyzed frames for Sections 3–6
            frame_list = analysis_result.get("frame_results") or []
            completed_frames = [f for f in frame_list if f.get("status") == "completed"]
            first_frame = completed_frames[0] if completed_frames else {}
            ai_det = first_frame.get("ai_detection") or {"model": "EfficientNet-B0", "status": "unavailable"}
            manip_det = first_frame.get("manipulation_detection") or {
                "model": "Image Manipulation Classifier",
                "status": "unavailable",
            }
            forensics = first_frame.get("forensic_findings") or {}
            xai = first_frame.get("explainability") or {}

        story.append(Paragraph("Section 3. AI-Generated Media Detection", styles["h2"]))
        ai_note = (
            "Frame-1 representative output shown below; see Section 7 for full timeline."
            if media_type == "video"
            else (ai_det.get("reason") or "Inference executed via loaded TensorFlow/Keras EfficientNet-B0.")
        )
        story.append(
            _kv_table(
                [
                    ("Model", str(ai_det.get("model", "EfficientNet-B0"))),
                    ("Status", str(ai_det.get("status", "N/A"))),
                    ("Predicted Class", str(ai_det.get("predicted_class") or "Unavailable")),
                    ("Confidence", _format_conf(ai_det.get("confidence"))),
                    ("Notes", str(ai_note)),
                ],
                styles,
            )
        )

        story.append(Paragraph("Section 4. Manipulation Detection", styles["h2"]))
        manip_note = (
            "Frame-1 representative output shown below; see Section 7 for full timeline."
            if media_type == "video"
            else (
                manip_det.get("reason")
                or "Inference executed via loaded TensorFlow/Keras Image Manipulation Classifier."
            )
        )
        story.append(
            _kv_table(
                [
                    ("Model", str(manip_det.get("model", "Image Manipulation Classifier"))),
                    ("Status", str(manip_det.get("status", "N/A"))),
                    ("Predicted Class", str(manip_det.get("predicted_class") or "Unavailable")),
                    ("Confidence", _format_conf(manip_det.get("confidence"))),
                    ("Interpretation", str(manip_note)),
                ],
                styles,
            )
        )

        # Section 5: Digital Forensic Analysis
        story.append(Paragraph("Section 5. Digital Forensic Analysis", styles["h2"]))
        ela = forensics.get("ela") or {}
        exif = forensics.get("exif") or {}
        noise = forensics.get("noise_analysis") or {}
        jpeg = forensics.get("jpeg_analysis") or {}

        forensic_rows = [
            (
                "Error Level Analysis (ELA)",
                f"Status: {ela.get('status', 'N/A')} | Indicator: {ela.get('indicator_level', 'N/A')} | "
                f"Mean Error: {ela.get('mean_error', 'N/A')} | Regional Ratio: {ela.get('regional_variance_ratio', 'N/A')}",
            ),
            (
                "EXIF Metadata",
                f"Status: {exif.get('status', 'N/A')} | Present: {exif.get('exif_present', 'N/A')} | "
                f"Camera: {exif.get('camera_make') or 'N/A'} {exif.get('camera_model') or ''} | "
                f"Software: {exif.get('software') or 'N/A'}",
            ),
            (
                "Noise Analysis",
                f"Status: {noise.get('status', 'N/A')} | Indicator: {noise.get('indicator_level', 'N/A')} | "
                f"Mean Residual: {noise.get('mean_residual', 'N/A')} | "
                f"Regional CV: {(noise.get('regional_block_std') or {}).get('coefficient_of_variation', 'N/A')}",
            ),
            (
                "JPEG Compression",
                f"Status: {jpeg.get('status', 'N/A')} | Native Tables: {jpeg.get('native_jpeg_tables_present', 'N/A')} | "
                f"8x8 Blockiness: {jpeg.get('blockiness_8x8_ratio', 'N/A')} | "
                f"Closest Q: {jpeg.get('closest_recompression_quality', 'N/A')}",
            ),
        ]
        story.append(_kv_table(forensic_rows, styles))

        # Section 6: Explainable AI Evidence
        story.append(Paragraph("Section 6. Explainable AI &amp; Visual Evidence", styles["h2"]))
        evidence_slots = [
            ("Original Preview", xai.get("original_preview_path")),
            ("Grad-CAM Heatmap", xai.get("heatmap_path")),
            ("Grad-CAM Overlay", xai.get("overlay_path")),
            ("ELA Visualization", xai.get("ela_map_path")),
            ("Noise Visualization", xai.get("noise_map_path")),
            ("U-Net Localization Overlay", xai.get("unet_overlay_path") or xai.get("mask_path")),
        ]
        rendered_cells: List[Any] = []
        for title, rel_path in evidence_slots:
            rl_img = _resolve_artifact_image(artifact_dir, rel_path)
            if rl_img is not None:
                rendered_cells.append([Paragraph(escape(title), styles["caption"]), rl_img])

        if rendered_cells:
            grid_rows: List[List[Any]] = []
            for i in range(0, len(rendered_cells), 2):
                left = rendered_cells[i]
                right = rendered_cells[i + 1] if i + 1 < len(rendered_cells) else [Paragraph("", styles["muted"])]
                grid_rows.append([left, right])
            img_grid = Table(grid_rows, colWidths=[3.35 * inch, 3.35 * inch])
            img_grid.setStyle(
                TableStyle(
                    [
                        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(img_grid)
        else:
            story.append(
                Paragraph(
                    _safe_text(
                        xai.get("reason")
                        or "No visual evidence images were available in the artifact directory for embedding."
                    ),
                    styles["muted"],
                )
            )

        # Section 7: Video Analysis
        story.append(Paragraph("Section 7. Video Analysis &amp; Timeline", styles["h2"]))
        if media_type == "video":
            summary = analysis_result.get("analysis_summary") or {}
            story.append(
                _kv_table(
                    [
                        ("Sampling Interval", f"{summary.get('sample_interval_seconds', 'N/A')} s"),
                        ("Frames Extracted", str(summary.get("frames_extracted", 0))),
                        ("Frames Analyzed", str(summary.get("frames_analyzed", 0))),
                        ("Failed Frames", str(summary.get("failed_frames", 0))),
                        ("Suspicious Frames", str(summary.get("suspicious_frames", 0))),
                    ],
                    styles,
                )
            )
            story.append(Spacer(1, 8))

            timeline = analysis_result.get("video_timeline") or []
            if timeline:
                tl_rows: List[List[Any]] = [
                    [
                        Paragraph("<b>Frame</b>", styles["caption"]),
                        Paragraph("<b>Timestamp</b>", styles["caption"]),
                        Paragraph("<b>AI Class</b>", styles["caption"]),
                        Paragraph("<b>Manip. Class</b>", styles["caption"]),
                        Paragraph("<b>Flagged</b>", styles["caption"]),
                        Paragraph("<b>Status</b>", styles["caption"]),
                    ]
                ]
                for item in timeline[:30]:
                    tl_rows.append(
                        [
                            Paragraph(_safe_text(item.get("frame_number")), styles["muted"]),
                            Paragraph(_safe_text(item.get("timestamp_formatted") or item.get("timestamp_seconds")), styles["muted"]),
                            Paragraph(_safe_text(item.get("ai_predicted_class") or "Unavailable"), styles["muted"]),
                            Paragraph(_safe_text(item.get("manipulation_predicted_class") or "Unavailable"), styles["muted"]),
                            Paragraph("Yes" if item.get("suspicious_indicator") else "No", styles["muted"]),
                            Paragraph(_safe_text(item.get("status")), styles["muted"]),
                        ]
                    )
                tl_table = Table(
                    tl_rows,
                    colWidths=[0.6 * inch, 1.15 * inch, 1.35 * inch, 1.45 * inch, 0.75 * inch, 1.4 * inch],
                )
                tl_table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), LIGHT_PURPLE),
                            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("PADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(tl_table)
                story.append(Spacer(1, 8))

                suspicious_items = [t for t in timeline if t.get("suspicious_indicator")]
                thumb_candidates = suspicious_items[:4] if suspicious_items else timeline[:4]
                thumb_cells = []
                for item in thumb_candidates:
                    rl_thumb = _resolve_artifact_image(
                        artifact_dir,
                        item.get("preview_path"),
                        max_width=2.8 * inch,
                        max_height=1.6 * inch,
                    )
                    if rl_thumb is not None:
                        cap = f"Frame {item.get('frame_number')} · {item.get('timestamp_formatted') or item.get('timestamp_seconds')}s"
                        thumb_cells.append([Paragraph(escape(cap), styles["caption"]), rl_thumb])

                if thumb_cells:
                    thumb_rows = []
                    for i in range(0, len(thumb_cells), 2):
                        left = thumb_cells[i]
                        right = thumb_cells[i + 1] if i + 1 < len(thumb_cells) else [Paragraph("", styles["muted"])]
                        thumb_rows.append([left, right])
                    thumb_grid = Table(thumb_rows, colWidths=[3.35 * inch, 3.35 * inch])
                    thumb_grid.setStyle(
                        TableStyle(
                            [
                                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_SLATE),
                                ("PADDING", (0, 0), (-1, -1), 6),
                            ]
                        )
                    )
                    story.append(thumb_grid)
        else:
            story.append(
                Paragraph("Not applicable — this investigation examined a single image file.", styles["muted"])
            )

    # Optional Groq AI Authenticity Assessment summary
    groq_data = analysis_result.get("groq_explanation") or analysis_result.get("gemini_explanation") or {}
    if groq_data.get("status") == "completed":
        story.append(Paragraph("Groq AI Image &amp; Media Authenticity Assessment", styles["h2"]))
        groq_rows: List[Tuple[str, str]] = []
        classification = groq_data.get("classification") or groq_data.get("final_assessment")
        if classification:
            groq_rows.append(("Classification", str(classification)))
        if groq_data.get("reliability"):
            groq_rows.append(("Reliability", str(groq_data.get("reliability"))))
        groq_rows.append(
            ("AI-Generated Explanation", str(groq_data.get("explanation") or groq_data.get("overall_assessment") or "N/A"))
        )
        if groq_data.get("evidence_ai_detection"):
            groq_rows.append(("AI Detection Evidence", str(groq_data.get("evidence_ai_detection"))))
        if groq_data.get("evidence_manipulation_detection"):
            groq_rows.append(("Manipulation Evidence", str(groq_data.get("evidence_manipulation_detection"))))
        if groq_data.get("evidence_forensic_analysis"):
            groq_rows.append(("Forensic Evidence", str(groq_data.get("evidence_forensic_analysis"))))
        groq_rows.append(
            ("Confidence", str(groq_data.get("confidence_summary") or groq_data.get("confidence_explanation") or "N/A"))
        )
        if groq_data.get("limitations"):
            groq_rows.append(("Important Limitations", "; ".join(str(x) for x in groq_data.get("limitations", []))))
        story.append(_kv_table(groq_rows, styles))

    # Section 8: Overall Assessment
    story.append(Paragraph("Section 8. Overall Assessment &amp; Limitations", styles["h2"]))
    overall = analysis_result.get("overall_assessment") or {}
    overall_rows: List[Tuple[str, str]] = [
        ("Assessment Label", str(overall.get("label", "Inconclusive"))),
        ("Explanation", str(overall.get("explanation", "N/A"))),
    ]
    if origin_attr:
        ai_orig = origin_attr.get("ai_generation_attribution") or {}
        ed_orig = origin_attr.get("editing_application_attribution") or {}
        c2pa_orig = origin_attr.get("c2pa_verification") or {}
        overall_rows.extend(
            [
                ("Origin Assessment", str(origin_attr.get("primary_statement") or "N/A")),
                (
                    "Predicted AI Generator",
                    f"{ai_orig.get('tool', 'N/A')} ({ai_orig.get('status', 'N/A')})",
                ),
                (
                    "Predicted Editing App",
                    f"{ed_orig.get('application', 'N/A')} ({ed_orig.get('status', 'N/A')})",
                ),
                (
                    "C2PA Content Credentials",
                    f"{c2pa_orig.get('status', 'NOT_FOUND')} | Claim Generator: {c2pa_orig.get('claim_generator') or 'None'}",
                ),
            ]
        )
    story.append(_kv_table(overall_rows, styles))
    story.append(Spacer(1, 6))

    limitations = analysis_result.get("limitations") or []
    if limitations:
        story.append(Paragraph("<b>Recorded Limitations &amp; Uncertainty:</b>", styles["body"]))
        for lim in limitations:
            story.append(Paragraph(f"• {_safe_text(lim)}", styles["muted"]))

    # Section 9: Mandatory Disclaimer
    story.append(Spacer(1, 10))
    story.append(Paragraph("Section 9. Disclaimer", styles["h2"]))
    disclaimer_box = Table(
        [[Paragraph(escape(MANDATORY_DISCLAIMER), styles["body"])]],
        colWidths=[6.7 * inch],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_PURPLE),
                ("BOX", (0, 0), (-1, -1), 0.75, PRIMARY_PURPLE),
                ("PADDING", (0, 0), (-1, -1), 10),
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
            title=f"REALITYCHECK AI Report - {analysis_id}",
            author="REALITYCHECK AI",
        )
        doc.build(story)
    except Exception as exc:
        logger.exception("ReportLab PDF generation failed for %s", analysis_id)
        raise PDFGenerationError(
            f"Failed to generate PDF investigation report ({type(exc).__name__})."
        ) from exc

    return output_pdf_path
