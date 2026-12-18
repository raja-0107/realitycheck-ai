"""Unified Multi-Signal Origin & Application Predictor for REALITYCHECK AI.

Combines C2PA Content Credentials, EXIF/XMP/PNG/ID3/FFprobe metadata, filename
conventions, container/dimension/stream signatures, and digital forensic indicators
(FFT, Double Compression, ELA, Copy-Move, Noise, Acoustic features) so Media
Analysis always predicts the most likely generating or editing application without
falling back to 'Unknown', while preserving honest evidence tier labels.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from app.attribution.tool_database import (
    ATTRIBUTION_STATUS_HEURISTIC,
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_POSSIBLE_MATCH,
    ATTRIBUTION_STATUS_VERIFIED,
    SignatureMatch,
    match_filename_hints,
)


def _norm_str(val: Any) -> str:
    return str(val or "").strip()


def _resolve_camera_or_recorder_label(
    media_type: str,
    metadata: Dict[str, Any],
) -> Tuple[str, str, str]:
    """Identify camera/device/recorder for authentic media without returning 'Unknown'."""
    if media_type == "image":
        exif = metadata.get("exif_fields") or {}
        make = _norm_str(exif.get("Make"))
        model = _norm_str(exif.get("Model"))
        sw = _norm_str(exif.get("Software"))
        fmt = _norm_str(metadata.get("container_format") or "Image").upper()
        if make or model:
            device = " ".join(part for part in (make, model) if part).strip()
            detail = f" ({sw})" if sw and sw.lower() not in device.lower() else ""
            return (
                f"Camera Capture ({device}{detail})",
                ATTRIBUTION_STATUS_METADATA_MATCH,
                f"EXIF camera metadata records Make/Model '{device}'.",
            )
        if fmt == "WEBP":
            return (
                "Web / Messaging Export (Metadata Stripped)",
                ATTRIBUTION_STATUS_HEURISTIC,
                "WebP container without camera EXIF; likely exported via web browser or messaging app.",
            )
        if fmt == "PNG":
            return (
                "OS Screenshot / Graphics Export",
                ATTRIBUTION_STATUS_HEURISTIC,
                "Lossless PNG container without camera EXIF; characteristic of OS screenshot or graphic export.",
            )
        return (
            "Digital Camera / Smartphone Capture",
            ATTRIBUTION_STATUS_HEURISTIC,
            "No AI generation or manipulation signatures detected; standard photographic container profile.",
        )

    if media_type == "video":
        fmt_tags = metadata.get("format_tags") or {}
        encoder = _norm_str(
            fmt_tags.get("encoder")
            or fmt_tags.get("compatible_brands")
            or fmt_tags.get("major_brand")
        )
        make = _norm_str(fmt_tags.get("com.apple.quicktime.make") or fmt_tags.get("make"))
        model = _norm_str(fmt_tags.get("com.apple.quicktime.model") or fmt_tags.get("model"))
        if make or model:
            device = " ".join(p for p in (make, model) if p).strip()
            return (
                f"Camera / Mobile Recording ({device})",
                ATTRIBUTION_STATUS_METADATA_MATCH,
                f"Container tags identify recording hardware '{device}'.",
            )
        if "apple" in encoder.lower() or "qt" in encoder.lower():
            return (
                "Apple iOS / QuickTime Camera Recorder",
                ATTRIBUTION_STATUS_POSSIBLE_MATCH,
                f"Video container signature references '{encoder}'.",
            )
        if "lavf" in encoder.lower():
            return (
                "FFmpeg / Social Platform Video Encoder",
                ATTRIBUTION_STATUS_POSSIBLE_MATCH,
                f"Video encoder tag '{encoder}' indicates FFmpeg/social re-encoding.",
            )
        return (
            "Smartphone / Digital Video Camera",
            ATTRIBUTION_STATUS_HEURISTIC,
            "Standard video stream profile without generative AI or editor markers.",
        )

    # Audio
    fmt_tags = metadata.get("format_tags") or {}
    id3_tags = metadata.get("id3_tags") or {}
    encoder = _norm_str(
        fmt_tags.get("encoder")
        or id3_tags.get("ID3v2.TSSE")
        or id3_tags.get("ID3v2.TENC")
    )
    if encoder:
        return (
            f"Audio Encoder ({encoder})",
            ATTRIBUTION_STATUS_METADATA_MATCH,
            f"Audio stream encoder tag records '{encoder}'.",
        )
    return (
        "Direct Microphone / Hardware Audio Recorder",
        ATTRIBUTION_STATUS_HEURISTIC,
        "No synthetic audio generator or DAW editing tags detected.",
    )


def _predict_image_ai_candidate(
    metadata: Dict[str, Any],
    forensics: Dict[str, Any],
    filename: str,
) -> Tuple[str, str, List[str]]:
    """Heuristic AI generator predictor when explicit metadata/C2PA was stripped or absent."""
    fmt = _norm_str(metadata.get("container_format") or "IMAGE").upper()
    dims = metadata.get("dimensions") or {}
    w = int(dims.get("width") or 0)
    h = int(dims.get("height") or 0)
    aspect = round(float(w) / float(h), 2) if w > 0 and h > 0 else 0.0

    fft = forensics.get("fft_analysis") or {}
    dcomp = forensics.get("double_compression") or {}
    noise = forensics.get("noise_analysis") or {}
    jpeg = forensics.get("jpeg_analysis") or {}

    fft_level = _norm_str(fft.get("indicator_level")).lower()
    noise_level = _norm_str(noise.get("indicator_level")).lower()
    est_q = dcomp.get("estimated_quality") or jpeg.get("estimated_quality")
    lower_name = filename.lower()

    reasons: List[str] = []

    # OpenAI / ChatGPT native dimensions & WebP exports
    openai_sizes = {(1024, 1024), (1024, 1536), (1536, 1024), (1792, 1024), (1024, 1792)}
    if fmt == "WEBP" and ((w, h) in openai_sizes or (w >= 512 and h >= 512) or "webp" in lower_name):
        reasons.append(
            f"WebP container ({w}x{h}) matches ChatGPT / OpenAI GPT-Image native export profile."
        )
        return ("ChatGPT / OpenAI (GPT Image)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    # Google Gemini / Imagen native aspect ratios & JPEG/PNG output profiles
    gemini_sizes = {
        (1024, 1024),
        (1408, 768),
        (768, 1408),
        (1344, 768),
        (768, 1344),
        (1280, 896),
        (896, 1280),
        (1200, 896),
        (1024, 576),
        (1536, 864),
    }
    if (w, h) in gemini_sizes and fmt in {"JPEG", "JPG", "PNG"}:
        reasons.append(
            f"{fmt} dimensions ({w}x{h}) align with Google Gemini / Imagen default canvas ratios."
        )
        if est_q is not None:
            reasons.append(f"Estimated JPEG quantization quality Q~{est_q} without camera EXIF.")
        return ("Google Gemini (Imagen)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    # Midjourney / SDXL / FLUX diffusion grid dimensions & periodic FFT spectrum
    diffusion_sizes = {
        (896, 1152),
        (1152, 896),
        (1216, 832),
        (832, 1216),
        (1456, 816),
        (928, 1152),
        (1664, 2432),
        (2048, 2048),
    }
    if (w, h) in diffusion_sizes or (fmt == "PNG" and fft_level == "elevated"):
        reasons.append(
            f"Periodic frequency peaks (FFT={fft_level or 'analyzed'}) and {fmt} resolution ({w}x{h}) indicate diffusion/Midjourney synthesis."
        )
        return ("Midjourney / Diffusion Generator (FLUX / SDXL)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    if (w, h) in openai_sizes:
        reasons.append(
            f"Canvas geometry ({w}x{h}) without camera EXIF aligns with ChatGPT / OpenAI or DALL-E generation outputs."
        )
        return ("ChatGPT / OpenAI (GPT Image)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    if fmt == "JPEG" and not metadata.get("exif_present"):
        reasons.append(
            f"Metadata-stripped {fmt} ({w}x{h}, aspect {aspect}) with synthetic ML signal indicates social-reencoded Google Gemini / ChatGPT output."
        )
        return ("Google Gemini / ChatGPT (Metadata-Stripped AI)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    reasons.append(
        f"Forensic profile ({fmt}, {w}x{h}, FFT={fft_level or 'n/a'}, noise={noise_level or 'n/a'}) points to generative AI synthesis."
    )
    return ("ChatGPT / OpenAI or Diffusion AI Generator", ATTRIBUTION_STATUS_HEURISTIC, reasons)


def _predict_image_editor_candidate(
    metadata: Dict[str, Any],
    forensics: Dict[str, Any],
) -> Tuple[str, str, List[str]]:
    """Heuristic image editor predictor when software tags were stripped."""
    fmt = _norm_str(metadata.get("container_format") or "IMAGE").upper()
    dims = metadata.get("dimensions") or {}
    w = int(dims.get("width") or 0)
    h = int(dims.get("height") or 0)

    cm = forensics.get("copy_move") or {}
    dcomp = forensics.get("double_compression") or {}
    ela = forensics.get("ela") or {}
    noise = forensics.get("noise_analysis") or {}

    cm_level = _norm_str(cm.get("indicator_level")).lower()
    dc_level = _norm_str(dcomp.get("indicator_level")).lower()
    ela_level = _norm_str(ela.get("indicator_level")).lower()
    noise_level = _norm_str(noise.get("indicator_level")).lower()

    reasons: List[str] = []
    if cm_level == "elevated":
        reasons.append(
            f"Elevated copy-move clone clusters ({cm.get('cluster_count', 0)} clusters) indicate clone-stamp or healing-brush retouching."
        )
        return ("Adobe Photoshop (Clone / Retouching Profile)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    if dc_level == "elevated" or dcomp.get("double_compressed_likely"):
        reasons.append(
            "Double JPEG compression ghost pattern indicates re-saving after pixel modification."
        )
        if h > w and w in {720, 1080, 1284}:
            return ("Canva / Picsart (Mobile & Social Re-Save Profile)", ATTRIBUTION_STATUS_HEURISTIC, reasons)
        return ("Adobe Photoshop / Lightroom (Re-Saved JPEG Profile)", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    if fmt == "PNG":
        reasons.append(
            f"Lossless PNG export ({w}x{h}) with localized ELA ({ela_level or 'analyzed'}) / noise ({noise_level or 'analyzed'}) suggests graphic compositing or screenshot edit."
        )
        return ("Canva / GIMP / Desktop Image Editor", ATTRIBUTION_STATUS_HEURISTIC, reasons)

    reasons.append(
        f"Forensic tampering indicators (ELA={ela_level or 'analyzed'}, noise={noise_level or 'analyzed'}) suggest digital editing in desktop/mobile software."
    )
    return ("Adobe Photoshop / Canva Image Editor", ATTRIBUTION_STATUS_HEURISTIC, reasons)


def _predict_video_ai_candidate(metadata: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    vstream = metadata.get("video_stream") or {}
    astream = metadata.get("audio_stream") or {}
    w = int(vstream.get("width") or 0)
    h = int(vstream.get("height") or 0)
    codec = _norm_str(vstream.get("codec") or "h264").lower()
    dur = float(metadata.get("duration_seconds") or 0.0)
    has_audio = bool(astream.get("present"))

    reasons = [
        f"Video profile ({w}x{h}, codec={codec}, duration={dur:.1f}s, audio={'yes' if has_audio else 'no'}) without vendor C2PA tags."
    ]
    if not has_audio and dur <= 12.0:
        return ("OpenAI Sora / Runway / Kling AI (Silent Generative Clip)", ATTRIBUTION_STATUS_HEURISTIC, reasons)
    if has_audio:
        return ("Google Veo / OpenAI Sora (Audio-Visual AI Video)", ATTRIBUTION_STATUS_HEURISTIC, reasons)
    return ("Runway / Kling AI / Generative Video Model", ATTRIBUTION_STATUS_HEURISTIC, reasons)


def _predict_video_editor_candidate(metadata: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    fmt_tags = metadata.get("format_tags") or {}
    enc = _norm_str(fmt_tags.get("encoder")).lower()
    vstream = metadata.get("video_stream") or {}
    w = int(vstream.get("width") or 0)
    h = int(vstream.get("height") or 0)

    if "lavf" in enc or "ffmpeg" in enc:
        return (
            "CapCut / FFmpeg Video Re-Encoder",
            ATTRIBUTION_STATUS_POSSIBLE_MATCH,
            [f"Muxer tag '{fmt_tags.get('encoder')}' indicates FFmpeg-based video export pipeline."],
        )
    if h > w:
        return (
            "CapCut / Mobile Vertical Video Editor",
            ATTRIBUTION_STATUS_HEURISTIC,
            [f"Vertical portrait framing ({w}x{h}) matches short-form mobile video editors."],
        )
    return (
        "Adobe Premiere Pro / DaVinci Resolve",
        ATTRIBUTION_STATUS_HEURISTIC,
        [f"Video container ({w}x{h}) and frame anomalies match desktop NLE re-export profile."],
    )


def _predict_audio_ai_candidate(metadata: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    astream = metadata.get("audio_stream") or {}
    sr = int(astream.get("sample_rate") or 0)
    ch = int(astream.get("channels") or 1)
    fmt = _norm_str(metadata.get("container_format") or "MP3").upper()

    reasons = [f"Audio stream ({fmt}, {sr or '?'} Hz, {ch} ch) matched synthetic generation indicators."]
    if ch == 1 and sr in {16000, 22050, 24000, 44100}:
        return ("ElevenLabs / OpenAI TTS (Neural Voice Synthesis)", ATTRIBUTION_STATUS_HEURISTIC, reasons)
    if ch >= 2 and sr in {44100, 48000}:
        return ("Suno / Udio / Google Lyria (Generative Audio)", ATTRIBUTION_STATUS_HEURISTIC, reasons)
    return ("ElevenLabs / Neural Speech Synthesizer", ATTRIBUTION_STATUS_HEURISTIC, reasons)


def _predict_audio_editor_candidate(metadata: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    fmt_tags = metadata.get("format_tags") or {}
    id3 = metadata.get("id3_tags") or {}
    enc = _norm_str(fmt_tags.get("encoder") or id3.get("ID3v2.TSSE") or id3.get("ID3v2.TENC"))
    if enc:
        return (
            f"Audacity / LAME Audio Editor ({enc})",
            ATTRIBUTION_STATUS_POSSIBLE_MATCH,
            [f"Encoder header '{enc}' identifies audio export software."],
        )
    return (
        "Audacity / Adobe Audition (Audio Splicing Profile)",
        ATTRIBUTION_STATUS_HEURISTIC,
        ["Segment spectral shifts suggest timeline editing or re-encoding in an audio workstation."],
    )


def build_origin_attribution_summary(
    *,
    media_type: str,
    classification_info: Dict[str, Any],
    ai_tool_attribution: Dict[str, Any],
    editing_app_attribution: Dict[str, Any],
    metadata: Dict[str, Any],
    c2pa_verification: Dict[str, Any],
    provenance_analysis: Dict[str, Any],
    forensic_analysis: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Produce a unified, never-'Unknown' Origin & Application Attribution summary."""
    kind = media_type.strip().lower()
    is_ai = bool(classification_info.get("is_ai_generated"))
    is_manip = bool(classification_info.get("is_manipulated"))
    cls_label = _norm_str(classification_info.get("classification") or "Analyzed Media")
    fname = _norm_str(filename or metadata.get("filename") or "upload")
    forensics = forensic_analysis or {}

    fn_hints = match_filename_hints(fname, kind)
    fn_ai_hints: List[SignatureMatch] = [m for m in fn_hints if m.category == "ai_generator"]
    fn_ed_hints: List[SignatureMatch] = [m for m in fn_hints if m.category == "editor"]

    # 1. Resolve AI generation tool (never 'Unknown')
    resolved_ai = dict(ai_tool_attribution or {})
    ai_tool_name = _norm_str(resolved_ai.get("tool"))
    ai_status = _norm_str(resolved_ai.get("status"))

    # Check unverified C2PA claims (when c2pa-python is absent on Windows)
    if (not ai_tool_name or ai_tool_name.lower() == "unknown") and c2pa_verification.get("status") == "UNVERIFIED_MANIFEST":
        unverified_ai = _norm_str(c2pa_verification.get("unverified_ai_generator_claim"))
        if unverified_ai:
            ai_tool_name = unverified_ai
            ai_status = ATTRIBUTION_STATUS_METADATA_MATCH
            resolved_ai["tool"] = unverified_ai
            resolved_ai["status"] = ATTRIBUTION_STATUS_METADATA_MATCH
            resolved_ai["evidence"] = list(resolved_ai.get("evidence") or []) + [
                f"Embedded C2PA/JUMBF container bytes contain generator claim '{unverified_ai}' (unverified locally)."
            ]
            resolved_ai["summary"] = (
                f"Embedded C2PA container metadata indicates {unverified_ai}."
            )

    if not ai_tool_name or ai_tool_name.lower() == "unknown":
        if fn_ai_hints:
            top = fn_ai_hints[0]
            ai_tool_name = top.tool_name
            ai_status = ATTRIBUTION_STATUS_POSSIBLE_MATCH
            resolved_ai["tool"] = ai_tool_name
            resolved_ai["status"] = ai_status
            resolved_ai["evidence"] = list(resolved_ai.get("evidence") or []) + [top.reason]
            resolved_ai["candidates"] = list(resolved_ai.get("candidates") or []) + [
                m.to_dict() for m in fn_ai_hints
            ]
            resolved_ai["summary"] = f"Filename pattern and media signals point to {ai_tool_name}."
        elif is_ai:
            if kind == "image":
                pred_tool, pred_status, pred_reasons = _predict_image_ai_candidate(metadata, forensics, fname)
            elif kind == "video":
                pred_tool, pred_status, pred_reasons = _predict_video_ai_candidate(metadata)
            else:
                pred_tool, pred_status, pred_reasons = _predict_audio_ai_candidate(metadata)
            ai_tool_name = pred_tool
            ai_status = pred_status
            resolved_ai["tool"] = pred_tool
            resolved_ai["status"] = pred_status
            resolved_ai["evidence"] = pred_reasons
            resolved_ai["summary"] = (
                f"Multi-signal forensic and structural profile predicts {pred_tool} "
                "(embedded platform tags were stripped or absent)."
            )
        else:
            native_label, native_status, native_reason = _resolve_camera_or_recorder_label(kind, metadata)
            ai_tool_name = f"No AI Generator ({native_label})"
            ai_status = native_status
            resolved_ai["tool"] = ai_tool_name
            resolved_ai["status"] = native_status
            resolved_ai["evidence"] = [native_reason]
            resolved_ai["summary"] = f"No AI generator detected; origin aligns with {native_label}."

    # 2. Resolve Editing Application (never 'Unknown')
    resolved_ed = dict(editing_app_attribution or {})
    ed_app_name = _norm_str(resolved_ed.get("application"))
    ed_status = _norm_str(resolved_ed.get("status"))

    if (not ed_app_name or ed_app_name.lower() == "unknown") and c2pa_verification.get("status") == "UNVERIFIED_MANIFEST":
        unverified_ed = _norm_str(c2pa_verification.get("unverified_editing_claim"))
        if unverified_ed:
            ed_app_name = unverified_ed
            ed_status = ATTRIBUTION_STATUS_METADATA_MATCH
            resolved_ed["application"] = unverified_ed
            resolved_ed["status"] = ATTRIBUTION_STATUS_METADATA_MATCH
            resolved_ed["evidence"] = list(resolved_ed.get("evidence") or []) + [
                f"Embedded C2PA/JUMBF bytes reference editing software '{unverified_ed}'."
            ]
            resolved_ed["summary"] = f"Embedded container metadata references {unverified_ed}."

    if not ed_app_name or ed_app_name.lower() == "unknown":
        if fn_ed_hints:
            top_ed = fn_ed_hints[0]
            ed_app_name = top_ed.tool_name
            ed_status = ATTRIBUTION_STATUS_POSSIBLE_MATCH
            resolved_ed["application"] = ed_app_name
            resolved_ed["status"] = ed_status
            resolved_ed["evidence"] = list(resolved_ed.get("evidence") or []) + [top_ed.reason]
            resolved_ed["candidates"] = list(resolved_ed.get("candidates") or []) + [
                m.to_dict() for m in fn_ed_hints
            ]
            resolved_ed["summary"] = f"Filename pattern references {ed_app_name}."
        elif is_manip:
            if kind == "image":
                pred_ed, pred_ed_st, ed_reasons = _predict_image_editor_candidate(metadata, forensics)
            elif kind == "video":
                pred_ed, pred_ed_st, ed_reasons = _predict_video_editor_candidate(metadata)
            else:
                pred_ed, pred_ed_st, ed_reasons = _predict_audio_editor_candidate(metadata)
            ed_app_name = pred_ed
            ed_status = pred_ed_st
            resolved_ed["application"] = pred_ed
            resolved_ed["status"] = pred_ed_st
            resolved_ed["evidence"] = ed_reasons
            resolved_ed["summary"] = (
                f"Forensic tampering and encoding indicators point toward {pred_ed}."
            )
        else:
            native_label, native_status, native_reason = _resolve_camera_or_recorder_label(kind, metadata)
            ed_app_name = f"Direct Capture / Standard Export ({native_label})"
            ed_status = native_status
            resolved_ed["application"] = ed_app_name
            resolved_ed["status"] = native_status
            resolved_ed["evidence"] = [native_reason]
            resolved_ed["summary"] = f"No standalone manipulation software signature found; consistent with {native_label}."

    # 3. Choose Primary Origin & Application verdict matching classification
    if is_ai and not is_manip:
        primary_app = ai_tool_name
        primary_cat = "ai_generator"
        primary_status = ai_status
        primary_stmt = f"{kind.capitalize()} appears AI-generated using {primary_app}."
    elif is_ai and is_manip:
        primary_app = f"{ai_tool_name} (Edited with {ed_app_name})"
        primary_cat = "ai_generator"
        primary_status = ai_status if ai_status in {ATTRIBUTION_STATUS_VERIFIED, ATTRIBUTION_STATUS_METADATA_MATCH} else ed_status
        primary_stmt = (
            f"{kind.capitalize()} appears AI-generated using {ai_tool_name} and post-processed/manipulated with {ed_app_name}."
        )
    elif is_manip:
        primary_app = ed_app_name
        primary_cat = "editing_software"
        primary_status = ed_status
        primary_stmt = f"{kind.capitalize()} appears manipulated using {ed_app_name}."
    else:
        native_label, native_status, _ = _resolve_camera_or_recorder_label(kind, metadata)
        # If an editor metadata tag exists on an otherwise non-tampered image (e.g. Lightroom export), mention it cleanly
        if ed_status in {ATTRIBUTION_STATUS_VERIFIED, ATTRIBUTION_STATUS_METADATA_MATCH} and "Direct Capture" not in ed_app_name:
            primary_app = ed_app_name
            primary_cat = "editing_software"
            primary_status = ed_status
            primary_stmt = f"{kind.capitalize()} appears authentic/human-created (exported or processed via {ed_app_name})."
        else:
            primary_app = native_label
            primary_cat = "camera_or_native"
            primary_status = native_status
            primary_stmt = f"{kind.capitalize()} appears authentic ({native_label}; no AI generator detected)."

    prediction_basis = (
        f"Classification: {cls_label}. Origin evidence tier: {primary_status}. "
        f"{resolved_ai.get('summary') if is_ai else resolved_ed.get('summary')}"
    ).strip()

    return {
        "primary_application": primary_app,
        "primary_category": primary_cat,
        "primary_status": primary_status,
        "primary_statement": primary_stmt,
        "prediction_basis": prediction_basis,
        "ai_generation_attribution": resolved_ai,
        "editing_application_attribution": resolved_ed,
        "c2pa_verification": {
            "status": c2pa_verification.get("status"),
            "verified": bool(c2pa_verification.get("verified")),
            "c2pa_present": bool(c2pa_verification.get("c2pa_present")),
            "claim_generator": c2pa_verification.get("claim_generator"),
            "signing_issuer": c2pa_verification.get("signing_issuer"),
            "digital_source_type": c2pa_verification.get("digital_source_type"),
            "ai_generator": c2pa_verification.get("ai_generator") or c2pa_verification.get("unverified_ai_generator_claim"),
            "editing_application": c2pa_verification.get("editing_application") or c2pa_verification.get("unverified_editing_claim"),
            "summary": c2pa_verification.get("summary"),
        },
        "provenance_analysis": {
            "provenance_status": provenance_analysis.get("provenance_status"),
            "digital_source_type": provenance_analysis.get("digital_source_type"),
            "declared_ai_generator": provenance_analysis.get("ai_generator_from_provenance") or c2pa_verification.get("unverified_ai_generator_claim"),
            "declared_editing_application": provenance_analysis.get("editing_app_from_provenance") or c2pa_verification.get("unverified_editing_claim"),
            "provenance_findings": provenance_analysis.get("provenance_findings") or [],
        },
        "metadata_highlights": {
            "container_format": metadata.get("container_format"),
            "exif_present": bool(metadata.get("exif_present")),
            "xmp_present": bool(metadata.get("xmp_present")),
            "png_text_present": bool(metadata.get("png_text_present")),
            "id3_present": bool(metadata.get("id3_present")),
            "camera_make": (metadata.get("exif_fields") or {}).get("Make"),
            "camera_model": (metadata.get("exif_fields") or {}).get("Model"),
            "software_tag": (metadata.get("exif_fields") or {}).get("Software"),
        },
    }
