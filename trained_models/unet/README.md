# Trained Models — Optional U-Net Region Localizer

Place trained TensorFlow 2.x / Keras U-Net segmentation weights here (`unet_localizer.keras` or `.h5`) along with `model_meta.json`:

```json
{
  "input_size": [256, 256],
  "color_mode": "RGB",
  "normalization": "rescale_0_1",
  "mask_threshold": 0.5
}
```

Per SRS Section 5.6, if trained weights are unavailable, `UNetRegionLocalizer` marks `unet_available: false` and never emits random weights or synthetic masks.
