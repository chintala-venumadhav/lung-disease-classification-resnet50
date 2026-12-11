"""
gradcam.py
----------
Grad-CAM (Gradient-weighted Class Activation Mapping) for ResNet50
chest X-ray classification models.
"""

import base64
import io
import os
import uuid

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image


def _split_transfer_model(model):
    """
    Split a transfer-learning model into (base_model, classifier_layers).
    Works with ResNet50_TransferLearning and DenseNet121_TransferLearning.
    """
    base_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) or "resnet" in layer.name.lower() or "densenet" in layer.name.lower():
            base_idx = idx
            break

    if base_idx is None:
        raise ValueError("Could not locate convolutional backbone layer for Grad-CAM.")

    return model.layers[base_idx], model.layers[base_idx + 1 :]


def compute_gradcam_heatmap(model, img_batch, class_index=None):
    """
    Compute a normalized [0, 1] Grad-CAM heatmap for `img_batch` (shape (1, H, W, 3)).
    """
    base_model, classifier_layers = _split_transfer_model(model)
    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs = base_model(img_tensor, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in classifier_layers:
            x = layer(x, training=False)
        if class_index is None:
            class_index = int(tf.argmax(x[0]))
        class_score = x[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradient computation returned None.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def create_gradcam_overlay(display_rgb, heatmap, alpha=0.40):
    """
    Overlay a normalized [0, 1] Grad-CAM heatmap onto an RGB uint8 X-ray image.
    Returns an RGB uint8 image of the same dimensions as `display_rgb`.
    """
    h, w = display_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_u8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    jet_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)

    base = np.clip(display_rgb, 0, 255).astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * jet_rgb.astype(np.float32)
    return np.uint8(np.clip(blended, 0, 255))


def generate_gradcam_artifacts(
    model,
    img_batch,
    display_rgb,
    class_index,
    output_dir=None,
    filename_prefix="gradcam",
):
    """
    Generate Grad-CAM overlay image, optionally save to disk, and return
    (overlay_rgb, saved_filename, base64_data_uri).
    """
    heatmap = compute_gradcam_heatmap(model, img_batch, class_index=class_index)
    overlay_rgb = create_gradcam_overlay(display_rgb, heatmap)

    saved_filename = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        saved_filename = f"{filename_prefix}_{uuid.uuid4().hex[:10]}.png"
        out_path = os.path.join(output_dir, saved_filename)
        Image.fromarray(overlay_rgb).save(out_path, format="PNG")

    buf = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    data_uri = f"data:image/png;base64,{b64}"

    return overlay_rgb, saved_filename, data_uri
