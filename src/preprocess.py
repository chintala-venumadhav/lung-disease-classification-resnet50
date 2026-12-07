"""
preprocess.py
-------------
STEP 2: Image preprocessing utilities (OpenCV based).

These functions are used by predict.py (for single-image prediction) and can
also be explored on their own. Bulk training/validation preprocessing is
handled automatically by Keras' ImageDataGenerator in train.py, which is the
standard beginner-friendly approach.

Run this file directly to sanity-check preprocessing on one sample image:
    python src/preprocess.py path/to/some_image.png
"""

import os
import sys
import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_image(image_path):
    """Read an image from disk using OpenCV (BGR format)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return img


def to_rgb(img_bgr):
    """OpenCV loads images as BGR; convert to RGB for TensorFlow/Keras models."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def resize_image(img, size=config.IMG_SIZE):
    """Resize image to the target size expected by the CNN/ResNet50/DenseNet121."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def apply_clahe(img_rgb):
    """
    Contrast Limited Adaptive Histogram Equalization.
    Improves contrast in chest X-ray/CT images, making lung markings clearer.
    Applied on the luminance channel only, then converted back to RGB.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)


def normalize_image(img):
    """Scale pixel values from [0, 255] to [0, 1]."""
    return img.astype("float32") / 255.0


def preprocess_for_prediction(image_path, size=config.IMG_SIZE, use_clahe=True):
    """
    Full preprocessing pipeline for a single new image, used before feeding
    it to a trained model for prediction.

    Steps: read -> RGB -> resize -> (optional) CLAHE contrast boost -> normalize
           -> add batch dimension.
    """
    img = load_image(image_path)
    img = to_rgb(img)
    img = resize_image(img, size)
    if use_clahe:
        img = apply_clahe(img)
    img = normalize_image(img)
    img = np.expand_dims(img, axis=0)  # shape: (1, H, W, 3)
    return img


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/preprocess.py <path_to_image>")
        sys.exit(1)

    path = sys.argv[1]
    processed = preprocess_for_prediction(path)
    print(f"Loaded and preprocessed image: {path}")
    print(f"Output array shape: {processed.shape}")
    print(f"Pixel value range: [{processed.min():.3f}, {processed.max():.3f}]")
