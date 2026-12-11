"""
evaluate.py
-----------
Evaluation on the held-out test set (data/test).
Generates:
  - Test loss & accuracy
  - Macro & weighted precision, recall, F1-score
  - Per-class precision, recall, F1-score, support
  - Confusion matrix PNG (outputs/plots/<name>_confusion_matrix.png)
  - Text report (outputs/reports/<name>_classification_report.txt)
  - Structured JSON metrics (outputs/reports/<name>_metrics.json)

Run:
    python src/evaluate.py --model resnet50_best.h5
    python src/evaluate.py --weights outputs/saved_models/resnet50_improved_best.h5 --name resnet50_improved
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
try:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    _HAS_SKLEARN = True
except (ImportError, OSError):
    _HAS_SKLEARN = False

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.preprocess import load_model_metadata, preprocess_rgb_array


def get_test_generator(preprocess_mode="rescale", use_clahe=False, batch_size=config.BATCH_SIZE):
    """Create unshuffled test generator matching the model's preprocessing metadata."""
    def _prep(img):
        return preprocess_rgb_array(img, preprocess_mode=preprocess_mode, use_clahe=use_clahe)

    test_datagen = ImageDataGenerator(preprocessing_function=_prep)
    return test_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=False,
    )


def plot_confusion_matrix(cm, class_names, report_name):
    """Save a 4x4 confusion matrix heatmap PNG."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"{report_name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    out_path = os.path.join(config.PLOTS_DIR, f"{report_name}_confusion_matrix.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved confusion matrix -> {out_path}")
    return out_path


def resolve_model_path(model_arg, weights_arg):
    """Resolve model path from --weights or --model argument."""
    if weights_arg:
        return weights_arg
    direct = os.path.join(config.SAVED_MODELS_DIR, model_arg)
    if os.path.exists(direct):
        return direct
    for ext in ("_best.h5", "_final.h5", "_best.keras"):
        candidate = os.path.join(config.SAVED_MODELS_DIR, f"{model_arg}{ext}")
        if os.path.exists(candidate):
            return candidate
    return os.path.join(config.SAVED_MODELS_DIR, f"{model_arg}_final.h5")


def evaluate_model(model_path, report_name=None, batch_size=config.BATCH_SIZE):
    """Evaluate a saved Keras model on data/test and save reports & plots."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    report_name = report_name or os.path.splitext(os.path.basename(model_path))[0]
    meta = load_model_metadata(model_path)
    preprocess_mode = meta.get("preprocess_mode", "rescale")
    use_clahe = bool(meta.get("use_clahe", False))

    print(f"Loading model from: {model_path}")
    print(f"Using preprocessing: mode={preprocess_mode}, clahe={use_clahe}")
    model = load_model(model_path, compile=False)
    model.compile(loss="categorical_crossentropy", metrics=["accuracy"])

    test_gen = get_test_generator(
        preprocess_mode=preprocess_mode,
        use_clahe=use_clahe,
        batch_size=batch_size,
    )

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)

    y_true = test_gen.classes
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    if _HAS_SKLEARN:
        acc = float(accuracy_score(y_true, y_pred))
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=list(range(len(config.CLASS_NAMES))), zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred)
        report_text = classification_report(
            y_true, y_pred, target_names=config.CLASS_NAMES, zero_division=0
        )
    else:
        num_cls = len(config.CLASS_NAMES)
        cm = np.zeros((num_cls, num_cls), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[int(t), int(p)] += 1
        acc = float(np.trace(cm) / max(len(y_true), 1))
        per_sup = cm.sum(axis=1)
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0).astype(np.float64) - tp
        fn = per_sup.astype(np.float64) - tp
        per_p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        per_r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        per_f1 = np.divide(2 * per_p * per_r, per_p + per_r, out=np.zeros_like(tp), where=(per_p + per_r) > 0)
        macro_p = float(np.mean(per_p))
        macro_r = float(np.mean(per_r))
        macro_f1 = float(np.mean(per_f1))
        weights = per_sup / max(per_sup.sum(), 1)
        weighted_p = float(np.sum(per_p * weights))
        weighted_r = float(np.sum(per_r * weights))
        weighted_f1 = float(np.sum(per_f1 * weights))
        lines = [f"{'':>18} {'precision':>9} {'recall':>9} {'f1-score':>9} {'support':>9}", ""]
        for i, cname in enumerate(config.CLASS_NAMES):
            lines.append(f"{cname:>18} {per_p[i]:9.2f} {per_r[i]:9.2f} {per_f1[i]:9.2f} {int(per_sup[i]):9d}")
        lines.append("")
        lines.append(f"{'accuracy':>18} {'':>9} {'':>9} {acc:9.2f} {int(len(y_true)):9d}")
        lines.append(f"{'macro avg':>18} {macro_p:9.2f} {macro_r:9.2f} {macro_f1:9.2f} {int(len(y_true)):9d}")
        lines.append(f"{'weighted avg':>18} {weighted_p:9.2f} {weighted_r:9.2f} {weighted_f1:9.2f} {int(len(y_true)):9d}")
        report_text = "\n".join(lines)

    cm_path = plot_confusion_matrix(cm, config.CLASS_NAMES, report_name)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Macro Precision: {macro_p:.4f} | Macro Recall: {macro_r:.4f} | Macro F1: {macro_f1:.4f}")
    print("\nClassification Report:\n")
    print(report_text)

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(config.REPORTS_DIR, f"{report_name}_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {report_name}\n")
        f.write(f"Model Path: {model_path}\n")
        f.write(f"Preprocess Mode: {preprocess_mode} (CLAHE={use_clahe})\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {acc:.4f}\n")
        f.write(f"Macro Precision: {macro_p:.4f}\n")
        f.write(f"Macro Recall: {macro_r:.4f}\n")
        f.write(f"Macro F1: {macro_f1:.4f}\n")
        f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
        f.write(report_text)

    metrics_payload = {
        "model_name": report_name,
        "model_path": model_path,
        "preprocess_mode": preprocess_mode,
        "use_clahe": use_clahe,
        "test_samples": int(len(y_true)),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": {
            cls_name: {
                "precision": round(float(per_p[i]), 4),
                "recall": round(float(per_r[i]), 4),
                "f1_score": round(float(per_f1[i]), 4),
                "support": int(per_sup[i]),
            }
            for i, cls_name in enumerate(config.CLASS_NAMES)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": cm_path,
        "classification_report_path": report_path,
    }

    json_path = os.path.join(config.REPORTS_DIR, f"{report_name}_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Saved classification report -> {report_path}")
    print(f"Saved JSON metrics -> {json_path}")
    return metrics_payload


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on data/test")
    parser.add_argument("--model", type=str, default="resnet50_best.h5", help="Model name or filename in outputs/saved_models")
    parser.add_argument("--weights", type=str, default=None, help="Explicit path to a .h5 or .keras model file")
    parser.add_argument("--name", type=str, default=None, help="Report output prefix")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    model_path = resolve_model_path(args.model, args.weights)
    evaluate_model(model_path, report_name=args.name, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
