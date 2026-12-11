"""
preprocess.py
-------------
Image preprocessing utilities (OpenCV + Keras ResNet50 compatible).

Supports both:
- "resnet50": optional CLAHE contrast enhancement + ImageNet Caffe preprocess_input
- "rescale": legacy [0, 1] normalization used by older checkpoints
"""

import json
import os
import sys

import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess_input

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_image(image_path):
    """Read an image from disk using OpenCV (BGR format)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return img


def load_image_from_source(image_source):
    """Load an image from a file path or raw bytes into BGR format."""
    if isinstance(image_source, (bytes, bytearray)):
        arr = np.frombuffer(bytes(image_source), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes.")
        return img
    return load_image(image_source)


def to_rgb(img_bgr):
    """OpenCV loads images as BGR; convert to RGB for TensorFlow/Keras models."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def resize_image(img, size=config.IMG_SIZE):
    """Resize image to the target size expected by the CNN/ResNet50/DenseNet121."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def apply_clahe(img_rgb):
    """
    Contrast Limited Adaptive Histogram Equalization.
    Improves contrast in chest X-ray images, making lung markings clearer.
    Applied on the luminance channel only, then converted back to RGB.
    """
    img_u8 = np.clip(img_rgb, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)


def normalize_image(img):
    """Scale pixel values from [0, 255] to [0, 1]."""
    return img.astype("float32") / 255.0


def preprocess_rgb_array(img_rgb, preprocess_mode="resnet50", use_clahe=True):
    """Preprocess an already-resized RGB array for the specified model mode."""
    arr = img_rgb
    if use_clahe:
        arr = apply_clahe(arr)

    if preprocess_mode == "resnet50":
        return resnet50_preprocess_input(arr.astype(np.float32))
    elif preprocess_mode == "rescale":
        return normalize_image(arr)
    else:
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")


def preprocess_for_prediction(image_path, size=config.IMG_SIZE, use_clahe=True):
    """
    Legacy single-image helper returning normalized [0, 1] batch tensor.
    Preserved for backward compatibility with existing scripts.
    """
    img = load_image(image_path)
    img = to_rgb(img)
    img = resize_image(img, size)
    if use_clahe:
        img = apply_clahe(img)
    img = normalize_image(img)
    return np.expand_dims(img, axis=0)


def preprocess_for_model(
    image_source,
    preprocess_mode="resnet50",
    use_clahe=True,
    size=config.IMG_SIZE,
):
    """
    Full preprocessing pipeline for inference from path or bytes.
    Returns (batch_tensor, display_rgb_uint8).
    """
    img_bgr = load_image_from_source(image_source)
    img_rgb = to_rgb(img_bgr)
    img_resized = resize_image(img_rgb, size)
    processed = preprocess_rgb_array(
        img_resized,
        preprocess_mode=preprocess_mode,
        use_clahe=use_clahe,
    )
    batch = np.expand_dims(processed, axis=0)
    return batch, img_resized


def get_model_meta_path(model_path):
    """Return sidecar metadata JSON path for a given model file."""
    stem, _ = os.path.splitext(model_path)
    return f"{stem}_meta.json"


def save_model_metadata(model_path, metadata):
    """Save preprocessing/architecture metadata alongside a saved model."""
    meta_path = get_model_meta_path(model_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return meta_path


def load_model_metadata(model_path):
    """
    Load preprocessing metadata for a saved model.
    Defaults to legacy rescale mode if no metadata file exists (safe for original baseline).
    """
    meta_path = get_model_meta_path(model_path)
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "preprocess_mode": "rescale",
        "use_clahe": False,
        "img_size": list(config.IMG_SIZE),
        "class_names": list(config.CLASS_NAMES),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/preprocess.py <path_to_image>")
        sys.exit(1)

    path = sys.argv[1]
    processed, _ = preprocess_for_model(path, preprocess_mode="resnet50", use_clahe=True)
    print(f"Loaded and preprocessed image: {path}")
    print(f"Output array shape: {processed.shape}")
    print(f"Pixel value range: [{processed.min():.3f}, {processed.max():.3f}]")
