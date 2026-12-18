# Trained Models — Image Manipulation Classifier (Phase 2)

Place the trained TensorFlow 2.x / Keras manipulation detection checkpoint here:

- `manipulation_classifier.keras` (or `.h5` / SavedModel)
- `class_labels.json` — index-to-class mapping, e.g. `{"0": "authentic", "1": "manipulated"}`
- `model_meta.json` — input size, color mode (`RGB`), normalization mode (`minus_1_to_1`), and optional `last_conv_layer_name`

To train on a labeled dataset (`train/` and `val/` folders):

```bash
python backend/scripts/train_manipulation.py --dataset-dir path/to/manipulation_dataset
```

If no checkpoint is present, `ImageManipulationDetector` honestly reports `status: "unavailable"` (`weights_missing`) without training a replacement or fabricating outputs.
