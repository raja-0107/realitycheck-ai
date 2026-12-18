# Synthetic / AI-Generated Audio Detector Checkpoint Directory

Place a trained TensorFlow 2.x / Keras audio classifier checkpoint here when available.

Supported checkpoint filenames (checked in order):
- `audio_detector.keras`
- `audio_synthetic_detector.keras`
- `model.keras`
- `audio_detector.h5`
- `model.h5`
- or a TensorFlow `SavedModel` directory containing `saved_model.pb`

Optional metadata files:
- `class_labels.json` — e.g. `{"0": "real_audio", "1": "synthetic_audio"}`
- `model_meta.json` — e.g. `{"input_shape": [128, 128, 1], "positive_label_index": 1, "last_conv_layer_name": "top_conv"}`

When no trained checkpoint is present, REALITYCHECK AI honestly reports `status: "unavailable"` (`weights_missing`) without generating fabricated predictions.
