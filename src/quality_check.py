"""
quality_check.py
----------------
Chest X-ray image quality validation utilities.

Checks file readability, resolution, blurriness (Laplacian variance),
contrast/exposure, aspect ratio, and color saturation (to warn when a
non-X-ray color photo is uploaded).
"""

import io
import os
import sys

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _decode_image_bgr(image_source):
    """Verify and decode an image from a file path or raw bytes into BGR + (w, h)."""
    if isinstance(image_source, (bytes, bytearray)):
        raw_bytes = bytes(image_source)
        if not raw_bytes:
            raise ValueError("Uploaded image file is empty.")
        pil_stream = io.BytesIO(raw_bytes)
        with Image.open(pil_stream) as img:
            img.verify()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        if not os.path.exists(image_source):
            raise FileNotFoundError(f"Image not found: {image_source}")
        with Image.open(image_source) as img:
            img.verify()
        img_bgr = cv2.imread(image_source, cv2.IMREAD_COLOR)

    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Unable to decode image pixels. File may be corrupted.")

    height, width = img_bgr.shape[:2]
    return img_bgr, width, height


def check_image_quality(image_source):
    """
    Run quality checks on a chest X-ray image (path or bytes).

    Returns a dictionary with:
        - is_valid (bool): False only for unreadable/corrupt or too-tiny images.
        - status (str): "good", "warning", or "invalid".
        - quality_score (int): 0-100 heuristic score.
        - errors (list[str]): Blocking issues.
        - warnings (list[str]): Non-blocking quality advisories.
        - metrics (dict): Width, height, blur_score, contrast_std, saturation_mean, etc.
    """
    errors = []
    warnings = []
    metrics = {}

    try:
        img_bgr, width, height = _decode_image_bgr(image_source)
    except (FileNotFoundError, UnidentifiedImageError, ValueError, OSError) as exc:
        return {
            "is_valid": False,
            "status": "invalid",
            "quality_score": 0,
            "errors": [f"Invalid or corrupted image file: {exc}"],
            "warnings": [],
            "metrics": {},
        }

    metrics["width"] = int(width)
    metrics["height"] = int(height)
    aspect_ratio = max(width / max(height, 1), height / max(width, 1))
    metrics["aspect_ratio"] = round(float(aspect_ratio), 2)

    if width < config.QUALITY_MIN_HARD_DIM or height < config.QUALITY_MIN_HARD_DIM:
        errors.append(
            f"Image resolution ({width}x{height}) is too small. "
            f"Minimum required is {config.QUALITY_MIN_HARD_DIM}x{config.QUALITY_MIN_HARD_DIM}."
        )

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(np.std(gray))
    mean_brightness = float(np.mean(gray))
    dark_ratio = float(np.mean(gray < 10))
    bright_ratio = float(np.mean(gray > 245))

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    saturation_mean = float(np.mean(hsv[:, :, 1]))

    metrics.update({
        "blur_score": round(blur_score, 2),
        "contrast_std": round(contrast_std, 2),
        "mean_brightness": round(mean_brightness, 2),
        "dark_clipped_ratio": round(dark_ratio, 3),
        "bright_clipped_ratio": round(bright_ratio, 3),
        "saturation_mean": round(saturation_mean, 2),
    })

    score = 100

    if width < config.QUALITY_WARN_DIM or height < config.QUALITY_WARN_DIM:
        warnings.append(
            f"Low resolution ({width}x{height}). Images >= {config.QUALITY_WARN_DIM}x{config.QUALITY_WARN_DIM} give more reliable predictions."
        )
        score -= 15

    if aspect_ratio > config.QUALITY_MAX_ASPECT_RATIO:
        warnings.append(
            f"Unusual aspect ratio ({aspect_ratio:.2f}:1) for a standard chest X-ray."
        )
        score -= 15

    if blur_score < config.QUALITY_BLUR_THRESHOLD:
        warnings.append(
            f"Image appears blurry (sharpness score: {blur_score:.1f})."
        )
        score -= 20

    if contrast_std < config.QUALITY_MIN_CONTRAST_STD:
        warnings.append(
            f"Low image contrast detected (std: {contrast_std:.1f})."
        )
        score -= 20

    if dark_ratio > 0.85 or bright_ratio > 0.85:
        warnings.append(
            "Extreme exposure detected (image is mostly black or mostly white)."
        )
        score -= 20

    if saturation_mean > config.QUALITY_MAX_SATURATION_MEAN:
        warnings.append(
            "Image has strong color saturation; please ensure you uploaded a chest X-ray image."
        )
        score -= 25

    score = max(0, min(100, score))

    if errors:
        status = "invalid"
        is_valid = False
        score = 0
    elif warnings:
        status = "warning"
        is_valid = True
    else:
        status = "good"
        is_valid = True

    return {
        "is_valid": is_valid,
        "status": status,
        "quality_score": int(score),
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }
