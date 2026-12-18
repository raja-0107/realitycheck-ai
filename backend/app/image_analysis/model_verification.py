"""Phase 3: Image model verification, environment inspection, and evaluation metrics."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import time
from typing import Any, Dict, List, Optional, Sequence

from app.image_analysis.efficientnet_detector import EfficientNetAIDetector
from app.image_analysis.manipulation_detector import ImageManipulationDetector
from app.image_analysis.unet_localizer import UNetRegionLocalizer


def _package_version(package_name: str) -> Optional[str]:
    """Return installed distribution version or None if unavailable."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def inspect_runtime_environment() -> Dict[str, Any]:
    """Record actual Python and dependency availability/versions without guessing."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {
            "tensorflow": {
                "installed": importlib.util.find_spec("tensorflow") is not None,
                "version": _package_version("tensorflow")
                or _package_version("tensorflow-cpu"),
            },
            "numpy": {
                "installed": importlib.util.find_spec("numpy") is not None,
                "version": _package_version("numpy"),
            },
            "pillow": {
                "installed": importlib.util.find_spec("PIL") is not None,
                "version": _package_version("pillow"),
            },
            "opencv": {
                "installed": importlib.util.find_spec("cv2") is not None,
                "version": _package_version("opencv-python-headless")
                or _package_version("opencv-python"),
            },
            "fastapi": {
                "installed": importlib.util.find_spec("fastapi") is not None,
                "version": _package_version("fastapi"),
            },
            "reportlab": {
                "installed": importlib.util.find_spec("reportlab") is not None,
                "version": _package_version("reportlab"),
            },
        },
    }


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute exact accuracy, per-class precision/recall/F1, and confusion matrix.

    Pure Python implementation so evaluation logic is testable anywhere.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty sample set.")

    ordered_labels: List[str] = (
        list(labels)
        if labels is not None
        else sorted(set(y_true) | set(y_pred))
    )
    label_to_idx = {label: idx for idx, label in enumerate(ordered_labels)}
    size = len(ordered_labels)
    matrix: List[List[int]] = [[0 for _ in range(size)] for _ in range(size)]

    correct = 0
    for true_lbl, pred_lbl in zip(y_true, y_pred):
        if true_lbl not in label_to_idx or pred_lbl not in label_to_idx:
            raise ValueError(
                f"Encountered label outside expected label set {ordered_labels}: "
                f"true={true_lbl!r}, pred={pred_lbl!r}"
            )
        matrix[label_to_idx[true_lbl]][label_to_idx[pred_lbl]] += 1
        if true_lbl == pred_lbl:
            correct += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, lbl in enumerate(ordered_labels):
        tp = matrix[idx][idx]
        fp = sum(matrix[r][idx] for r in range(size) if r != idx)
        fn = sum(matrix[idx][c] for c in range(size) if c != idx)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[lbl] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1_score": round(f1, 6),
            "support": support,
        }

    total = len(y_true)
    return {
        "total_samples": total,
        "accuracy": round(correct / total, 6),
        "labels": ordered_labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


def verify_model_contract(
    detector: Any,
    sample_rgb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Verify a detector's load state, metadata contract, and optional inference check."""
    info = detector.health_info()
    report: Dict[str, Any] = {
        "model": info,
        "contract_verified": False,
        "inference_smoke_test": {
            "executed": False,
            "status": "not_run",
            "inference_ms": None,
            "probability_sum_valid": None,
        },
    }

    if not detector.is_loaded:
        report["inference_smoke_test"]["status"] = "skipped_model_not_loaded"
        return report

    if sample_rgb is None:
        report["inference_smoke_test"]["status"] = "skipped_no_sample_image"
        return report

    start = time.perf_counter()
    if hasattr(detector, "predict"):
        output = detector.predict(sample_rgb)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        probs = output.get("class_probabilities") or {}
        prob_sum = sum(probs.values()) if probs else 0.0
        prob_valid = bool(probs) and abs(prob_sum - 1.0) <= 1e-2
        passed = output.get("status") == "completed" and prob_valid
        report["contract_verified"] = passed
        report["inference_smoke_test"] = {
            "executed": True,
            "status": "passed" if passed else "failed",
            "inference_ms": round(elapsed_ms, 2),
            "probability_sum_valid": prob_valid,
            "output_status": output.get("status"),
        }
    elif hasattr(detector, "localize"):
        output = detector.localize(sample_rgb)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        mask = output.get("mask_array")
        passed = bool(output.get("unet_available")) and mask is not None
        report["contract_verified"] = passed
        report["inference_smoke_test"] = {
            "executed": True,
            "status": "passed" if passed else "failed",
            "inference_ms": round(elapsed_ms, 2),
            "mask_shape": list(mask.shape) if mask is not None else None,
        }

    return report


def verify_all_models(
    efficientnet: Optional[EfficientNetAIDetector] = None,
    manipulation: Optional[ImageManipulationDetector] = None,
    unet: Optional[UNetRegionLocalizer] = None,
    sample_rgb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run Phase 3 contract verification across all configured image models."""
    eff = efficientnet or EfficientNetAIDetector()
    manip = manipulation or ImageManipulationDetector()
    seg = unet or UNetRegionLocalizer()

    if eff.status == "uninitialized":
        eff.load()
    if manip.status == "uninitialized":
        manip.load()
    if seg.status == "uninitialized":
        seg.load()

    return {
        "environment": inspect_runtime_environment(),
        "models": {
            "efficientnet": verify_model_contract(eff, sample_rgb=sample_rgb),
            "manipulation_classifier": verify_model_contract(manip, sample_rgb=sample_rgb),
            "unet": verify_model_contract(seg, sample_rgb=sample_rgb),
        },
    }
