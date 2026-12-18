"""Reproducible training script for Phase 2: Image Manipulation Classifier (Keras).

Run manually locally or on Google Colab Free on a labeled dataset structured as:
    dataset_dir/
      train/
        authentic/
        manipulated/
      val/
        authentic/
        manipulated/

Outputs saved to trained_models/manipulation_classifier/:
  - manipulation_classifier.keras
  - class_labels.json
  - model_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.image_analysis.manipulation_detector import build_manipulation_classifier_model


def train_manipulation_classifier(
    dataset_dir: Path,
    output_dir: Path,
    epochs: int = 10,
    fine_tune_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    image_size: int = 224,
) -> None:
    """Train and export the MobileNetV2 manipulation classifier using TensorFlow 2.x/Keras."""
    import tensorflow as tf

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train/' and 'val/' directories inside {dataset_dir}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError("At least 2 class subdirectories are required for training.")

    rescale = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=autotune).prefetch(
        autotune
    )
    val_ds = val_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=autotune).prefetch(
        autotune
    )

    model = build_manipulation_classifier_model(
        num_classes=num_classes,
        input_shape=(image_size, image_size, 3),
        weights="imagenet",
        trainable_backbone=False,
    )

    loss_fn = (
        "binary_crossentropy"
        if num_classes == 2
        else "sparse_categorical_crossentropy"
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    if fine_tune_epochs > 0:
        for layer in model.layers:
            if not isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate * 0.1),
            loss=loss_fn,
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
        )

    eval_loss, eval_acc = model.evaluate(val_ds, verbose=0)

    checkpoint_path = output_dir / "manipulation_classifier.keras"
    model.save(checkpoint_path)

    class_labels = {str(idx): name for idx, name in enumerate(class_names)}
    (output_dir / "class_labels.json").write_text(
        json.dumps(class_labels, indent=2), encoding="utf-8"
    )

    positive_index = (
        class_names.index("manipulated") if "manipulated" in class_names else 1
    )
    meta = {
        "model_name": "Image Manipulation Classifier",
        "architecture": "tf.keras.applications.MobileNetV2",
        "input_size": [image_size, image_size],
        "color_mode": "RGB",
        "normalization": "minus_1_to_1",
        "output_activation": "sigmoid" if num_classes == 2 else "softmax",
        "positive_label_index": positive_index,
        "tensorflow_version": tf.__version__,
        "val_loss": round(float(eval_loss), 6),
        "val_accuracy": round(float(eval_acc), 6),
    }
    (output_dir / "model_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved model to {checkpoint_path} (val_accuracy={eval_acc:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Phase 2 Keras Image Manipulation Classifier."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=settings.manipulation_dir)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    train_manipulation_classifier(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
