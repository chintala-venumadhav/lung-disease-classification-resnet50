import os
import sys
import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Add project root to path
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import config


CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral_Pneumonia"
]


def load_model(model_path):
    print(f"Loading model from: {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return tf.keras.models.load_model(model_path)


def predict_image(model, image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    img = image.load_img(
        image_path,
        target_size=config.IMG_SIZE
    )

    img_array = image.img_to_array(img)

    # Same preprocessing used during training
    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    predictions = model.predict(
        img_array,
        verbose=0
    )[0]

    predicted_index = np.argmax(predictions)

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = predictions[predicted_index] * 100

    return predicted_class, confidence, predictions


def main():

    parser = argparse.ArgumentParser(
        description="Predict lung disease from an X-ray image"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to X-ray image"
    )

    parser.add_argument(
        "--model",
        default="resnet50_best.h5",
        help="Model filename"
    )

    args = parser.parse_args()

    model_path = os.path.join(
        config.SAVED_MODELS_DIR,
        args.model
    )

    model = load_model(model_path)

    predicted_class, confidence, probabilities = predict_image(
        model,
        args.image
    )

    print("\n==============================")
    print("     LUNG DISEASE PREDICTION")
    print("==============================")

    print(f"\nImage: {args.image}")

    print(f"\nPrediction: {predicted_class}")

    print(f"Confidence: {confidence:.2f}%")

    print("\nClass probabilities:")

    for class_name, probability in zip(
        CLASS_NAMES,
        probabilities
    ):
        print(
            f"  {class_name:20s}: "
            f"{probability * 100:.2f}%"
        )

    print("\n==============================")

    print(
        "\nNote: This prediction is for "
        "educational/research purposes only "
        "and should not be used as a medical diagnosis."
    )


if __name__ == "__main__":
    main()