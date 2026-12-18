# REALITYCHECK AI — Model Documentation

## Phase 1: AI-Generated Image Detection (`EfficientNet-B0`)

- **Framework**: TensorFlow 2.x / Keras (`tf.keras.applications.EfficientNetB0`) — PyTorch is not used.
- **Module**: `backend/app/image_analysis/efficientnet_detector.py`
- **Preprocessing**: `backend/app/image_analysis/preprocessing.py`
  - Default input shape: `224 x 224 x 3` (`RGB`, `float32`)
  - Default normalization: `efficientnet_built_in` (`[0, 255]` float32 passed to Keras `EfficientNetB0` internal rescaling stem; overridden automatically if `model_meta.json` specifies `rescale_0_1` or `minus_1_to_1`).
- **Expected Checkpoint Artifacts (`trained_models/efficientnet/`)**:
  - `.keras` or `.h5` trained model file (e.g., `efficientnet_ai_detector.keras`)
  - `class_labels.json` (default mapping `{"0": "real", "1": "ai_generated"}`)
  - `model_meta.json` (input size, color mode, normalization, `positive_label_index`, `last_conv_layer_name`)
- **Training Script**: `backend/scripts/train_efficientnet.py`
- **Missing-Weights Behavior**: Reports `status: "unavailable"` (`weights_missing`) and `confidence: null` without fabricating outputs.

---

## Phase 2: Image Manipulation Detection & Optional U-Net Localization

### 1. Image Manipulation Classifier
- **Framework**: TensorFlow 2.x / Keras (`tf.keras.applications.MobileNetV2` transfer-learning classifier or any compatible `.keras`/`.h5` checkpoint loaded from `trained_models/manipulation_classifier/`)
- **Module**: `backend/app/image_analysis/manipulation_detector.py`
- **Default Preprocessing**: `224 x 224 x 3` (`RGB`), `minus_1_to_1` normalization (overridden by `model_meta.json` when present to preserve original model expectations).
- **Default Class Mapping**: `{"0": "authentic", "1": "manipulated"}` (overridden by `class_labels.json`).
- **Training Script**: `backend/scripts/train_manipulation.py`
- **Missing-Weights Behavior**: Reports `status: "unavailable"` (`weights_missing`) without training a replacement during analysis.

### 2. Optional U-Net Suspicious-Region Localizer
- **Framework**: TensorFlow 2.x / Keras U-Net encoder-decoder (`backend/app/image_analysis/unet_localizer.py`)
- **Default Preprocessing**: `256 x 256 x 3` (`RGB`), `rescale_0_1` (`[0.0, 1.0]`).
- **Missing-Weights Behavior**: Strictly optional. When weights are missing in `trained_models/unet/`, reports `unet_available: false` and `mask_array: null`—never creates fake masks or uses random weights.
