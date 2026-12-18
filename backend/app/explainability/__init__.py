"""Phase 8 Explainable AI modules (Grad-CAM, overlays, and visual evidence)."""

from app.explainability.gradcam import (
    GradCamResult,
    compute_gradcam_heatmap,
    find_target_conv_layer,
    render_heatmap_and_overlay,
)
from app.explainability.visualizations import (
    EXPLAINABILITY_LIMITATIONS,
    VISUALIZATION_EXPLANATIONS,
    create_unet_overlay,
    generate_gradcam_for_registry,
)

__all__ = [
    "EXPLAINABILITY_LIMITATIONS",
    "GradCamResult",
    "VISUALIZATION_EXPLANATIONS",
    "compute_gradcam_heatmap",
    "create_unet_overlay",
    "find_target_conv_layer",
    "generate_gradcam_for_registry",
    "render_heatmap_and_overlay",
]
