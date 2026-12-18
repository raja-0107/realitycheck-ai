"""Phase 6: Uncertainty-aware video-level assessment across sampled frame results."""

from __future__ import annotations

from typing import Any, Dict, List

from app.services.evidence_aggregator import (
    ASSESSMENT_AI_GENERATED,
    ASSESSMENT_INCOMPLETE,
    ASSESSMENT_INCONCLUSIVE,
    ASSESSMENT_MANIPULATED,
    ASSESSMENT_MULTIPLE,
    ASSESSMENT_NO_STRONG_INDICATORS,
)


def aggregate_video_assessment(
    frame_results: List[Dict[str, Any]],
    sample_interval_seconds: float,
    total_video_frames: int,
    ai_model_loaded: bool,
    manipulation_model_loaded: bool,
) -> Dict[str, Any]:
    """Summarize frame-level findings into an uncertainty-aware video assessment.

    Rules enforced per SRS Section 6.5 & 6.6:
      - Never label a whole video suspicious from a single isolated frame prediction.
      - Never blindly average confidence scores across different models.
      - Account for failed frames and interval sampling coverage.
    """
    frames_extracted = len(frame_results)
    completed_frames = [f for f in frame_results if f.get("status") == "completed"]
    failed_frames = frames_extracted - len(completed_frames)
    frames_analyzed = len(completed_frames)

    suspicious_frames = [
        f for f in completed_frames if f.get("suspicious_indicator", False)
    ]
    suspicious_count = len(suspicious_frames)

    ai_flagged_frames = 0
    manip_flagged_frames = 0
    forensic_flagged_frames = 0

    for frame in completed_frames:
        label = (frame.get("overall_assessment") or {}).get("label", "")
        if label == ASSESSMENT_AI_GENERATED:
            ai_flagged_frames += 1
        elif label == ASSESSMENT_MANIPULATED:
            manip_flagged_frames += 1
        elif label == ASSESSMENT_MULTIPLE:
            ai_flagged_frames += 1
            manip_flagged_frames += 1

        forensics = frame.get("forensic_findings") or {}
        if (
            (forensics.get("ela") or {}).get("indicator_level") == "elevated"
            or (forensics.get("noise_analysis") or {}).get("indicator_level") == "elevated"
        ):
            forensic_flagged_frames += 1

    limitations: List[str] = [
        f"Video was sampled at {sample_interval_seconds:.2f}s intervals ({frames_extracted} frames extracted out of ~{total_video_frames} total frames); intermediate frames were not inspected.",
        "Frame-level indicators are automated investigative cues and not definitive proof of video authenticity or tampering.",
    ]
    if failed_frames > 0:
        limitations.append(
            f"{failed_frames} sampled frame(s) failed during processing and were excluded from completed counts."
        )
    if not ai_model_loaded:
        limitations.append("EfficientNet-B0 weights were not loaded during video analysis.")
    if not manipulation_model_loaded:
        limitations.append("Image Manipulation Classifier weights were not loaded during video analysis.")

    if frames_analyzed == 0 or (not ai_model_loaded and not manipulation_model_loaded):
        overall_label = ASSESSMENT_INCOMPLETE
        explanation = (
            "Video frames were extracted, but deep-learning classifiers were unavailable or all frame analyses failed."
        )
    elif suspicious_count == 0:
        if not (ai_model_loaded and manipulation_model_loaded):
            overall_label = ASSESSMENT_INCOMPLETE
            explanation = (
                "No suspicious indicators were found in analyzed frames, though one classification model was unavailable."
            )
        else:
            overall_label = ASSESSMENT_NO_STRONG_INDICATORS
            explanation = (
                f"Across {frames_analyzed} analyzed frame(s), no consistent suspicious indicators were detected."
            )
    elif suspicious_count == 1 and frames_analyzed >= 2:
        # SRS 6.5: Do not label a whole video fake merely because one frame has a suspicious prediction
        overall_label = ASSESSMENT_INCONCLUSIVE
        explanation = (
            f"Only 1 of {frames_analyzed} analyzed frames exhibited a suspicious indicator; "
            "an isolated single-frame flag is insufficient for a video-level finding."
        )
    else:
        suspicious_ratio = suspicious_count / frames_analyzed
        if ai_flagged_frames >= 2 and manip_flagged_frames >= 2:
            overall_label = ASSESSMENT_MULTIPLE
            explanation = (
                f"Multiple frames ({suspicious_count}/{frames_analyzed}, {suspicious_ratio:.0%}) "
                "showed both AI-generation and manipulation/forensic indicators."
            )
        elif ai_flagged_frames >= max(2, suspicious_count // 2) and suspicious_ratio >= 0.25:
            overall_label = ASSESSMENT_AI_GENERATED
            explanation = (
                f"{suspicious_count} of {frames_analyzed} sampled frames ({suspicious_ratio:.0%}) "
                "showed consistent AI-generated characteristics."
            )
        elif manip_flagged_frames >= max(2, suspicious_count // 2) and suspicious_ratio >= 0.25:
            overall_label = ASSESSMENT_MANIPULATED
            explanation = (
                f"{suspicious_count} of {frames_analyzed} sampled frames ({suspicious_ratio:.0%}) "
                "showed consistent manipulation indicators."
            )
        else:
            overall_label = ASSESSMENT_INCONCLUSIVE
            explanation = (
                f"{suspicious_count} of {frames_analyzed} sampled frames showed scattered indicators "
                "without consistent multi-frame pattern agreement."
            )

    return {
        "frames_extracted": frames_extracted,
        "frames_analyzed": frames_analyzed,
        "failed_frames": failed_frames,
        "suspicious_frames": suspicious_count,
        "suspicious_ratio": round(suspicious_count / frames_analyzed, 4)
        if frames_analyzed > 0
        else 0.0,
        "ai_flagged_frames": ai_flagged_frames,
        "manipulation_flagged_frames": manip_flagged_frames,
        "forensic_flagged_frames": forensic_flagged_frames,
        "overall_assessment": {
            "label": overall_label,
            "explanation": explanation,
        },
        "limitations": limitations,
    }
