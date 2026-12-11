"""
predict.py
----------
CLI prediction on a single chest X-ray image with quality checking
and metadata-aware preprocessing.
"""

import argparse
import os
import sys

import numpy as np
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.preprocess import load_model_metadata, preprocess_for_model
from src.quality_check import check_image_quality


CLASS_NAMES = config.CLASS_NAMES


def load_model(model_path):
    """Load a trained Keras model from disk."""
    print(f"Loading model from: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return tf.keras.models.load_model(model_path, compile=False)


def predict_image(model, image_path, model_path=None):
    """Run quality check, preprocess, and predict on a chest X-ray image."""
    quality = check_image_quality(image_path)
    if not quality["is_valid"]:
        raise ValueError("; ".join(quality["errors"]))

    meta = load_model_metadata(model_path) if model_path else {
        "preprocess_mode": "rescale",
        "use_clahe": False,
        "img_size": list(config.IMG_SIZE),
    }

    batch, _ = preprocess_for_model(
        image_path,
        preprocess_mode=meta.get("preprocess_mode", "rescale"),
        use_clahe=bool(meta.get("use_clahe", False)),
        size=tuple(meta.get("img_size", config.IMG_SIZE)),
    )

    predictions = model.predict(batch, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index] * 100)
    return predicted_class, confidence, predictions, quality


def main():
    parser = argparse.ArgumentParser(description="Predict lung disease from a chest X-ray image")
    parser.add_argument("--image", required=True, help="Path to chest X-ray image")
    parser.add_argument("--model", default="resnet50_best.h5", help="Model filename in outputs/saved_models")
    args = parser.parse_args()

    model_path = args.model if os.path.isabs(args.model) else os.path.join(config.SAVED_MODELS_DIR, args.model)
    model = load_model(model_path)

    predicted_class, confidence, probabilities, quality = predict_image(
        model, args.image, model_path=model_path
    )

    print("\n==============================")
    print("     LUNG DISEASE PREDICTION")
    print("==============================")
    print(f"\nImage: {args.image}")
    print(f"Quality Status: {quality['status'].upper()} (Score: {quality['quality_score']}/100)")
    for w in quality["warnings"]:
        print(f"  [Warning] {w}")

    print(f"\nPrediction: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    print("\nClass probabilities:")
    for class_name, probability in zip(CLASS_NAMES, probabilities):
        print(f"  {class_name:20s}: {probability * 100:.2f}%")
    print("\n==============================")
    print(
        "\nNote: This prediction is for educational/research purposes only "
        "and should not be used as a medical diagnosis."
    )


if __name__ == "__main__":
    main()
