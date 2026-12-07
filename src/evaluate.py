"""
evaluate.py
-----------
STEP 9: Evaluation on the held-out test set.
Generates: test accuracy/loss, confusion matrix image, classification
report (precision/recall/F1 per class), saved as files in outputs/.

Run:
    python src/evaluate.py --model cnn
    python src/evaluate.py --model resnet50_best.h5
    python src/evaluate.py --model densenet121

Expected output:
    - Printed test accuracy and loss.
    - outputs/plots/<model_name>_confusion_matrix.png
    - outputs/reports/<model_name>_classification_report.txt
"""

import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_test_generator():
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=False,  # IMPORTANT: keep order so predictions line up with labels
    )
    return test_gen


def plot_confusion_matrix(cm, class_names, model_name):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    out_path = os.path.join(config.PLOTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved confusion matrix -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, default="cnn",
        choices=["cnn", "resnet50_best.h5", "densenet121"],
    )
    parser.add_argument(
        "--weights", type=str, default=None,
        help="Optional explicit path to a .h5 file. "
             "Defaults to outputs/saved_models/<model>_final.h5"
    )
    args = parser.parse_args()

    model_path = args.weights or os.path.join(
        config.SAVED_MODELS_DIR, f"{args.model}_final.h5"
    )
    if not os.path.exists(model_path):
        print(f"ERROR: Model file not found: {model_path}")
        print("Train the model first: python src/train.py --model", args.model)
        return

    print(f"Loading model from: {model_path}")
    model = load_model(model_path)

    print(f"Loading test data from: {config.TEST_DIR}")
    test_gen = get_test_generator()

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    print("\nGenerating predictions for confusion matrix / classification report...")
    y_true = test_gen.classes
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, config.CLASS_NAMES, args.model)

    report = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES)
    print("\nClassification Report:\n")
    print(report)

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(config.REPORTS_DIR, f"{args.model}_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        f.write(report)
    print(f"Saved classification report -> {report_path}")


if __name__ == "__main__":
    main()
