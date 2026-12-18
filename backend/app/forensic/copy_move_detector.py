"""Copy-Move / Clone Region Detection using Self-Matching Local Keypoints."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def run_copy_move_analysis(rgb_image: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
    """Detect duplicated / cloned regions inside a single image via ORB keypoint self-matching.

    Clusters non-local keypoint matches with consistent geometric displacement vectors
    `(dx, dy)` to suppress flat background false matches while highlighting copied objects.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {rgb_image.shape}.")

    img_u8 = rgb_image.astype(np.uint8)
    h, w = img_u8.shape[:2]
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)

    # Cap detection resolution cleanly for deterministic speed
    diag = float(np.hypot(h, w))
    min_spatial_dist = max(18.0, 0.035 * diag)

    orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    overlay = img_u8.copy()
    matched_pairs: List[Tuple[Tuple[int, int], Tuple[int, int], float]] = []

    if descriptors is not None and len(keypoints) >= 12:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn_matches = matcher.knnMatch(descriptors, descriptors, k=4)

        for candidates in knn_matches:
            if not candidates:
                continue
            q_idx = candidates[0].queryIdx
            p1 = keypoints[q_idx].pt
            for m in candidates:
                t_idx = m.trainIdx
                if t_idx <= q_idx:
                    continue
                if m.distance > 34:
                    continue
                p2 = keypoints[t_idx].pt
                spatial_dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                if spatial_dist < min_spatial_dist:
                    continue
                matched_pairs.append(
                    (
                        (int(round(p1[0])), int(round(p1[1]))),
                        (int(round(p2[0])), int(round(p2[1]))),
                        float(m.distance),
                    )
                )
                break

    # Quantize displacement vectors into 8px shift bins to find coherent cloned patches
    quant_bin = 8
    shift_bins: Counter[Tuple[int, int]] = Counter()
    binned_pairs: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], Tuple[int, int], float]]] = {}
    for p1, p2, dist in matched_pairs:
        dx = int(round((p2[0] - p1[0]) / quant_bin))
        dy = int(round((p2[1] - p1[1]) / quant_bin))
        # Canonical sign so opposite directions cluster cleanly
        key = (dx, dy) if (dx, dy) >= (-dx, -dy) else (-dx, -dy)
        shift_bins[key] += 1
        binned_pairs.setdefault(key, []).append((p1, p2, dist))

    coherent_clusters = [
        (vec, pairs)
        for vec, pairs in binned_pairs.items()
        if len(pairs) >= 5
    ]
    coherent_clusters.sort(key=lambda item: len(item[1]), reverse=True)

    clustered_match_count = sum(len(pairs) for _, pairs in coherent_clusters)
    largest_cluster_size = len(coherent_clusters[0][1]) if coherent_clusters else 0

    # Render clone pairs cleanly onto overlay visualization
    for cluster_idx, (_vec, pairs) in enumerate(coherent_clusters[:4]):
        line_color = (220, 38, 38) if cluster_idx == 0 else (124, 58, 237)
        for p1, p2, _dist in pairs[:60]:
            cv2.circle(overlay, p1, 4, (16, 185, 129), -1)
            cv2.circle(overlay, p2, 4, (245, 158, 11), -1)
            cv2.line(overlay, p1, p2, line_color, 1, lineType=cv2.LINE_AA)

    indicator_level = "low"
    if largest_cluster_size >= 12 or len(coherent_clusters) >= 2:
        indicator_level = "elevated"
    elif largest_cluster_size >= 5:
        indicator_level = "moderate"

    summary: Dict[str, Any] = {
        "status": "completed",
        "method": "ORB Keypoint Self-Matching & Geometric Displacement Clustering",
        "keypoints_detected": len(keypoints) if keypoints is not None else 0,
        "raw_nonlocal_matches": len(matched_pairs),
        "coherent_cluster_count": len(coherent_clusters),
        "clustered_match_pairs": clustered_match_count,
        "largest_cluster_pairs": largest_cluster_size,
        "indicator_level": indicator_level,
        "caveats": [
            "Identical repeating natural textures (brick walls, window panes, crowds, leaves) can trigger legitimate clone clusters.",
            "Aggressive smoothing or rotation/scaling of a pasted object reduces ORB keypoint self-matches.",
        ],
    }
    return summary, overlay
