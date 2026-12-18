# Trained Models — EfficientNet-B0 (Phase 1)

Place the trained TensorFlow 2.x / Keras AI-generated image detection checkpoint here:

- `efficientnet_ai_detector.keras` (or `.h5` / SavedModel)
- `class_labels.json` — index-to-class mapping, e.g. `{"0": "real", "1": "ai_generated"}`
- `model_meta.json` — input size, color mode (`RGB`), normalization mode (`efficientnet_built_in`), and optional `last_conv_layer_name`

To train from scratch using a labeled dataset (`train/` and `val/` folders):

```bash
python backend/scripts/train_efficientnet.py --dataset-dir path/to/dataset
```

If no checkpoint is present, `EfficientNetAIDetector` honestly reports `status: "unavailable"` (`weights_missing`) and never fabricates predictions.
