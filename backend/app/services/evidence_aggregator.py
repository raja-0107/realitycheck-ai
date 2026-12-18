"""Phase 5 / Section 8: Uncertainty-aware multi-source evidence aggregation."""

from __future__ import annotations

from typing import Any, Dict, List

ASSESSMENT_NO_STRONG_INDICATORS = "No strong suspicious indicators detected"
ASSESSMENT_AI_GENERATED = "Potentially AI-generated characteristics detected"
ASSESSMENT_MANIPULATED = "Potential image manipulation indicators detected"
ASSESSMENT_MULTIPLE = "Multiple suspicious indicators detected"
ASSESSMENT_INCONCLUSIVE = "Inconclusive"
ASSESSMENT_INCOMPLETE = "Analysis incomplete"

AI_POSITIVE_KEYWORDS = ("ai", "fake", "synthetic", "generated", "diffusion", "gan")
MANIP_POSITIVE_KEYWORDS = ("manipulated", "tampered", "spliced", "forged", "edited", "copy_move")


def _matches_positive(predicted_class: Any, keywords: tuple[str, ...]) -> bool:
    if not predicted_class:
        return False
    lowered = str(predicted_class).strip().lower()
    if any(neg in lowered for neg in ("real", "authentic", "original", "clean", "unmodified")):
        return False
    return any(kw in lowered for kw in keywords)


def aggregate_image_evidence(
    ai_detection: Dict[str, Any],
    manipulation_detection: Dict[str, Any],
    forensic_analysis: Dict[str, Any],
    unet_result: Dict[str, Any],
    confidence_threshold: float = 0.60,
) -> Dict[str, Any]:
    """Aggregate raw AI model outputs and digital forensic findings without score averaging.

    Every finding records its exact source and preserves uncertainty rather than
    fabricating a universal authenticity percentage.
    """
    findings: List[Dict[str, Any]] = []
    limitations: List[str] = []

    ai_status = ai_detection.get("status")
    manip_status = manipulation_detection.get("status")
    ai_available = ai_status == "completed"
    manip_available = manip_status == "completed"

    ai_suspicious = False
    ai_borderline = False
    if ai_available:
        pred = ai_detection.get("predicted_class")
        conf = ai_detection.get("confidence") or 0.0
        if _matches_positive(pred, AI_POSITIVE_KEYWORDS):
            if conf >= confidence_threshold:
                ai_suspicious = True
                findings.append(
                    {
                        "source": "EfficientNet-B0",
                        "category": "ai_detection",
                        "level": "suspicious",
                        "summary": f"Predicted '{pred}' with model confidence {conf:.1%}.",
                    }
                )
            else:
                ai_borderline = True
                findings.append(
                    {
                        "source": "EfficientNet-B0",
                        "category": "ai_detection",
                        "level": "borderline",
                        "summary": f"Low-confidence prediction '{pred}' ({conf:.1%}); treated as inconclusive.",
                    }
                )
        else:
            findings.append(
                {
                    "source": "EfficientNet-B0",
                    "category": "ai_detection",
                    "level": "nominal",
                    "summary": f"Predicted '{pred}' ({conf:.1%}).",
                }
            )
    else:
        limitations.append(
            f"AI-generated image detector unavailable ({ai_detection.get('reason') or ai_status})."
        )

    manip_suspicious = False
    manip_borderline = False
    if manip_available:
        pred = manipulation_detection.get("predicted_class")
        conf = manipulation_detection.get("confidence") or 0.0
        if _matches_positive(pred, MANIP_POSITIVE_KEYWORDS):
            if conf >= confidence_threshold:
                manip_suspicious = True
                findings.append(
                    {
                        "source": "Image Manipulation Classifier",
                        "category": "manipulation_detection",
                        "level": "suspicious",
                        "summary": f"Predicted '{pred}' with model confidence {conf:.1%}.",
                    }
                )
            else:
                manip_borderline = True
                findings.append(
                    {
                        "source": "Image Manipulation Classifier",
                        "category": "manipulation_detection",
                        "level": "borderline",
                        "summary": f"Low-confidence prediction '{pred}' ({conf:.1%}); treated as inconclusive.",
                    }
                )
        else:
            findings.append(
                {
                    "source": "Image Manipulation Classifier",
                    "category": "manipulation_detection",
                    "level": "nominal",
                    "summary": f"Predicted '{pred}' ({conf:.1%}).",
                }
            )
    else:
        limitations.append(
            f"Manipulation classifier unavailable ({manipulation_detection.get('reason') or manip_status})."
        )

    # Optional U-Net localization
    if unet_result.get("unet_available"):
        ratio = unet_result.get("suspicious_area_ratio") or 0.0
        findings.append(
            {
                "source": "U-Net Region Localizer",
                "category": "localization",
                "level": "elevated" if ratio >= 0.05 else "nominal",
                "summary": f"Localized mask flagged {ratio:.1%} of pixels above threshold.",
            }
        )
    else:
        limitations.append(
            "U-Net suspicious-region localization unavailable (no trained segmentation weights loaded)."
        )

    # Forensic indicators (kept strictly distinct from model probabilities)
    elevated_forensics: List[str] = []
    ela = forensic_analysis.get("ela") or {}
    if ela.get("status") == "completed":
        lvl = ela.get("indicator_level", "low")
        if lvl == "elevated":
            elevated_forensics.append("ELA regional recompression variance")
        findings.append(
            {
                "source": "Error Level Analysis (ELA)",
                "category": "forensic",
                "level": lvl,
                "summary": f"ELA indicator level: {lvl} (regional ratio {ela.get('regional_variance_ratio')}).",
            }
        )

    noise = forensic_analysis.get("noise_analysis") or {}
    if noise.get("status") == "completed":
        lvl = noise.get("indicator_level", "low")
        if lvl == "elevated":
            elevated_forensics.append("spatial noise variance inconsistency")
        cv_val = (noise.get("regional_block_std") or {}).get("coefficient_of_variation")
        findings.append(
            {
                "source": "Noise Residual Analysis",
                "category": "forensic",
                "level": lvl,
                "summary": f"Noise variation level: {lvl} (regional CV {cv_val}).",
            }
        )

    jpeg = forensic_analysis.get("jpeg_analysis") or {}
    if jpeg.get("status") == "completed":
        lvl = jpeg.get("indicator_level", "low")
        if lvl == "elevated":
            elevated_forensics.append("8x8 JPEG block discontinuity")
        findings.append(
            {
                "source": "JPEG Compression Analysis",
                "category": "forensic",
                "level": lvl,
                "summary": f"JPEG blockiness indicator: {lvl} (ratio {jpeg.get('blockiness_8x8_ratio')}).",
            }
        )

    exif = forensic_analysis.get("exif") or {}
    if exif.get("status") == "completed":
        hints = exif.get("software_hints_detected") or []
        findings.append(
            {
                "source": "EXIF Metadata Analysis",
                "category": "forensic",
                "level": "informational",
                "summary": (
                    f"EXIF present; software hints: {', '.join(hints)}."
                    if hints
                    else ("EXIF metadata present." if exif.get("exif_present") else "No EXIF metadata present (not proof of tampering).")
                ),
            }
        )

    fft = forensic_analysis.get("fft_analysis") or {}
    if fft.get("status") == "completed":
        lvl = fft.get("indicator_level", "low")
        if lvl == "elevated":
            elevated_forensics.append("periodic 2D FFT spectral peaks")
        findings.append(
            {
                "source": "2D FFT Spectrum Analysis",
                "category": "forensic",
                "level": lvl,
                "summary": (
                    f"Spectral spike ratio {fft.get('spectral_spike_ratio')} "
                    f"(high/low energy ratio {fft.get('high_to_low_ratio')}; indicator: {lvl})."
                ),
            }
        )

    double_comp = forensic_analysis.get("double_compression") or {}
    if double_comp.get("status") == "completed":
        lvl = double_comp.get("indicator_level", "low")
        if lvl == "elevated":
            elevated_forensics.append("JPEG double-compression ghost contrast")
        findings.append(
            {
                "source": "JPEG Ghost & Double-Compression Scan",
                "category": "forensic",
                "level": lvl,
                "summary": (
                    f"Ghost contrast ratio {double_comp.get('ghost_contrast_ratio')} "
                    f"at Q={double_comp.get('peak_ghost_quality')} (indicator: {lvl})."
                ),
            }
        )

    copy_move = forensic_analysis.get("copy_move") or {}
    if copy_move.get("status") == "completed":
        lvl = copy_move.get("indicator_level", "low")
        if lvl == "elevated":
            elevated_forensics.append("clustered copy-move clone keypoints")
        findings.append(
            {
                "source": "Copy-Move Clone Detector",
                "category": "forensic",
                "level": lvl,
                "summary": (
                    f"Coherent clone clusters: {copy_move.get('coherent_cluster_count', 0)} "
                    f"(largest cluster {copy_move.get('largest_cluster_pairs', 0)} pairs; indicator: {lvl})."
                ),
            }
        )

    limitations.append(
        "Automated deep-learning scores and forensic indicators assist investigation and cannot guarantee authenticity or manipulation."
    )

    # Qualified assessment decision without arbitrary numerical averaging
    if not ai_available and not manip_available:
        label = ASSESSMENT_INCOMPLETE
        explanation = (
            "Deep-learning classifiers are currently unavailable because trained weights are not loaded; "
            "only digital forensic indicators were evaluated."
        )
    elif ai_suspicious and (manip_suspicious or bool(elevated_forensics)):
        label = ASSESSMENT_MULTIPLE
        explanation = (
            "EfficientNet-B0 flagged potential AI-generated characteristics alongside manipulation or elevated forensic indicators."
        )
    elif manip_suspicious and bool(elevated_forensics):
        label = ASSESSMENT_MULTIPLE
        explanation = (
            "The manipulation classifier flagged potential tampering alongside elevated digital forensic indicators."
        )
    elif ai_suspicious:
        label = ASSESSMENT_AI_GENERATED
        explanation = (
            "EfficientNet-B0 detected patterns associated with AI-generated imagery; independent verification is recommended."
        )
    elif manip_suspicious:
        label = ASSESSMENT_MANIPULATED
        explanation = (
            "The manipulation classifier detected potential editing indicators; verify against forensic maps and context."
        )
    elif ai_borderline or manip_borderline or bool(elevated_forensics):
        label = ASSESSMENT_INCONCLUSIVE
        explanation = (
            "Borderline classifier confidence or isolated forensic anomalies were observed without consistent multi-model confirmation."
        )
    elif not (ai_available and manip_available):
        label = ASSESSMENT_INCOMPLETE
        explanation = (
            "One of the required classification models is unavailable; available checks showed no strong suspicious indicators."
        )
    else:
        label = ASSESSMENT_NO_STRONG_INDICATORS
        explanation = (
            "Neither loaded classifier nor forensic checks flagged strong suspicious indicators; this does not guarantee authenticity."
        )

    return {
        "label": label,
        "explanation": explanation,
        "suspicious_indicator_present": bool(
            ai_suspicious or manip_suspicious or elevated_forensics
        ),
        "supporting_findings": findings,
        "limitations": limitations,
    }
