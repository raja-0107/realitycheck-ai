"""Phase 3: Evaluate and verify trained image models using actual weights and test data.

Usage:
    python backend/scripts/evaluate_models.py
    python backend/scripts/evaluate_models.py --efficientnet-test-dir path/to/val --manipulation-test-dir path/to/val
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.image_analysis.efficientnet_detector import EfficientNetAIDetector
from app.image_analysis.manipulation_detector import ImageManipulationDetector
from app.image_analysis.model_verification import (
    compute_classification_metrics,
    verify_all_models,
)
from app.image_analysis.preprocessing import load_rgb_image_from_bytes
from app.image_analysis.unet_localizer import UNetRegionLocalizer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def evaluate_classifier_on_directory(detector: Any, test_dir: Path) -> Dict[str, Any]:
    """Evaluate a loaded classifier on a folder structured as test_dir/<class_name>/*."""
    if not detector.is_loaded:
        return {
            "executed": False,
            "status": "skipped_model_not_loaded",
            "reason": detector.status_reason,
        }
    if not test_dir.is_dir():
        return {
            "executed": False,
            "status": "skipped_dataset_missing",
            "reason": f"Test directory not found: {test_dir}",
        }

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies_ms: List[float] = []
    failed_files: List[str] = []

    for class_subdir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        true_label = class_subdir.name
        for img_path in sorted(class_subdir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                rgb = load_rgb_image_from_bytes(img_path.read_bytes())
                t0 = time.perf_counter()
                result = detector.predict(rgb)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if result.get("status") == "completed" and result.get("predicted_class"):
                    y_true.append(true_label)
                    y_pred.append(str(result["predicted_class"]))
                    latencies_ms.append(elapsed_ms)
                else:
                    failed_files.append(img_path.name)
            except Exception:
                failed_files.append(img_path.name)

    if not y_true:
        return {
            "executed": False,
            "status": "no_valid_samples",
            "failed_files": failed_files,
        }

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["mean_inference_ms"] = round(sum(latencies_ms) / len(latencies_ms), 2)
    metrics["failed_files"] = failed_files
    return {
        "executed": True,
        "status": "completed",
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify loaded REALITYCHECK AI models and evaluate on labeled directories."
    )
    parser.add_argument("--efficientnet-test-dir", type=Path, default=None)
    parser.add_argument("--manipulation-test-dir", type=Path, default=None)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=settings.project_root / "documentation" / "verification_evidence.json",
    )
    args = parser.parse_args()

    eff = EfficientNetAIDetector()
    manip = ImageManipulationDetector()
    unet = UNetRegionLocalizer()
    eff.load()
    manip.load()
    unet.load()

    sample_rgb: Optional[Any] = None
    try:
        import numpy as np

        sample_rgb = np.full((224, 224, 3), 127, dtype=np.uint8)
    except ImportError:
        pass

    report = verify_all_models(
        efficientnet=eff,
        manipulation=manip,
        unet=unet,
        sample_rgb=sample_rgb,
    )

    evaluations: Dict[str, Any] = {}
    if args.efficientnet_test_dir is not None:
        evaluations["efficientnet"] = evaluate_classifier_on_directory(
            eff, args.efficientnet_test_dir
        )
    if args.manipulation_test_dir is not None:
        evaluations["manipulation_classifier"] = evaluate_classifier_on_directory(
            manip, args.manipulation_test_dir
        )

    report["dataset_evaluations"] = evaluations
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
