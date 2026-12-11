"""
train.py
--------
Train CNN / ResNet50 / DenseNet121 models on the chest X-ray dataset.

Improvements for ResNet50:
- Proper ImageNet preprocessing (resnet50.preprocess_input) + optional CLAHE
- X-ray-safe data augmentation (rotation, shift, zoom, brightness, horizontal flip)
- Class imbalance handling via balanced or smoothed inverse-frequency weights
- Label-smoothed categorical crossentropy loss
- Two-stage training: Stage 1 (head warmup) + Stage 2 (fine-tune conv5_block*)
- Saves candidate checkpoints to `<output_name>_best.keras` / `.h5` plus `_meta.json`
  so existing `resnet50_best.h5` is never overwritten until tested & verified.
"""

import os
import sys
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

try:
    from sklearn.utils.class_weight import compute_class_weight
except (ImportError, OSError):
    compute_class_weight = None

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models.cnn_model import build_cnn_model
from models.resnet_model import build_resnet_model, unfreeze_resnet_top_blocks
from models.densenet_model import build_densenet_model
from src.preprocess import preprocess_rgb_array, save_model_metadata


def make_preprocessing_fn(preprocess_mode, use_clahe):
    """Build a per-image preprocessing function for Keras ImageDataGenerator."""
    def _preprocess(img):
        return preprocess_rgb_array(
            img,
            preprocess_mode=preprocess_mode,
            use_clahe=use_clahe,
        )
    return _preprocess


def get_data_generators(preprocess_mode="resnet50", use_clahe=True, batch_size=config.BATCH_SIZE):
    """Create training (augmented) and validation (unaugmented) generators."""
    prep_fn = make_preprocessing_fn(preprocess_mode, use_clahe)

    train_datagen = ImageDataGenerator(
        preprocessing_function=prep_fn,
        rotation_range=10,
        width_shift_range=0.06,
        height_shift_range=0.06,
        zoom_range=0.10,
        brightness_range=(0.85, 1.15),
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(
        preprocessing_function=prep_fn,
    )

    train_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=True,
        seed=config.SEED,
    )

    val_gen = val_datagen.flow_from_directory(
        config.VAL_DIR,
        target_size=config.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=False,
    )

    return train_gen, val_gen


def calculate_class_weights(train_gen, balance_mode="smoothed"):
    """
    Compute class weights to mitigate dataset imbalance.
    - 'balanced': standard inverse frequency weights
    - 'smoothed': inverse frequency raised to 0.75 power (reduces gradient spikes)
    - 'none': equal weights
    """
    if balance_mode == "none":
        return None

    classes = train_gen.classes
    class_ids = np.unique(classes)

    if compute_class_weight is not None:
        weights = compute_class_weight(
            class_weight="balanced",
            classes=class_ids,
            y=classes,
        )
    else:
        counts = np.array([np.sum(classes == c) for c in class_ids], dtype=np.float64)
        weights = len(classes) / (len(class_ids) * counts)

    if balance_mode == "smoothed":
        weights = np.power(weights, 0.75)

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(class_ids, weights)
    }

    print(f"\nClass weights ({balance_mode}):")
    for class_id, weight in class_weights.items():
        print(f"  {config.CLASS_NAMES[class_id]}: {weight:.3f}")

    return class_weights


def build_model(model_name):
    """Instantiate the requested model architecture."""
    input_shape = (*config.IMG_SIZE, config.IMG_CHANNELS)

    if model_name == "cnn":
        return build_cnn_model(input_shape, config.NUM_CLASSES)
    elif model_name == "resnet50":
        return build_resnet_model(input_shape, config.NUM_CLASSES)
    elif model_name == "densenet121":
        return build_densenet_model(input_shape, config.NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def plot_history(history_dict, output_name):
    """Plot accuracy and loss curves from a combined history dictionary."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history_dict["accuracy"], label="Train Accuracy")
    axes[0].plot(history_dict["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{output_name} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history_dict["loss"], label="Train Loss")
    axes[1].plot(history_dict["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{output_name} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(config.PLOTS_DIR, f"{output_name}_accuracy_loss.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved training curves -> {out_path}")


def _merge_histories(h1, h2=None):
    merged = {k: list(v) for k, v in h1.history.items()}
    if h2 is not None:
        for k, v in h2.history.items():
            merged.setdefault(k, []).extend(list(v))
    return merged


def _make_callbacks(checkpoint_path, patience_es=4, patience_lr=2):
    return [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description="Train lung disease classification model")
    parser.add_argument("--model", type=str, default="resnet50", choices=["cnn", "resnet50", "densenet121"])
    parser.add_argument("--output-name", type=str, default=None, help="Base name for saved artifacts (defaults to --model)")
    parser.add_argument("--epochs", type=int, default=8, help="Stage 1 (head warmup) epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=0, help="Stage 2 fine-tuning epochs (ResNet50)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Stage 1 learning rate")
    parser.add_argument("--fine-tune-lr", type=float, default=config.FINE_TUNE_LR, help="Stage 2 fine-tune learning rate")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--preprocess-mode", type=str, default=None, choices=["resnet50", "rescale"])
    parser.add_argument("--no-clahe", action="store_true", help="Disable CLAHE contrast enhancement")
    parser.add_argument("--balance-mode", type=str, default="smoothed", choices=["smoothed", "balanced", "none"])
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Optional cap on train steps per epoch")
    parser.add_argument("--val-steps", type=int, default=None, help="Optional cap on validation steps")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initial-epoch", type=int, default=0)

    args = parser.parse_args()

    output_name = args.output_name or args.model
    preprocess_mode = args.preprocess_mode or ("resnet50" if args.model == "resnet50" else "rescale")
    use_clahe = (not args.no_clahe) if preprocess_mode == "resnet50" else False

    os.makedirs(config.SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    print(f"Building data generators (preprocess={preprocess_mode}, clahe={use_clahe})...")
    train_gen, val_gen = get_data_generators(
        preprocess_mode=preprocess_mode,
        use_clahe=use_clahe,
        batch_size=args.batch_size,
    )
    print(f"Classes found: {train_gen.class_indices}")

    class_weights = calculate_class_weights(train_gen, balance_mode=args.balance_mode)

    checkpoint_path = os.path.join(config.SAVED_MODELS_DIR, f"{output_name}_best.keras")
    checkpoint_h5_path = os.path.join(config.SAVED_MODELS_DIR, f"{output_name}_best.h5")
    final_path = os.path.join(config.SAVED_MODELS_DIR, f"{output_name}_final.h5")

    if args.resume and os.path.exists(checkpoint_path):
        print(f"\nLoading saved model: {checkpoint_path}")
        model = tf.keras.models.load_model(checkpoint_path)
    else:
        print(f"\nBuilding model: {args.model}")
        model = build_model(args.model)

    loss_fn = CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING)
    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.summary()

    print("\n--- Stage 1: Head Warmup Training ---")
    fit_kwargs = {
        "validation_data": val_gen,
        "initial_epoch": args.initial_epoch,
        "epochs": args.epochs,
        "callbacks": _make_callbacks(checkpoint_path),
        "class_weight": class_weights,
    }
    if args.steps_per_epoch:
        fit_kwargs["steps_per_epoch"] = args.steps_per_epoch
    if args.val_steps:
        fit_kwargs["validation_steps"] = args.val_steps

    history1 = model.fit(train_gen, **fit_kwargs)
    history2 = None

    if args.fine_tune_epochs > 0 and args.model == "resnet50":
        print(f"\n--- Stage 2: Fine-Tuning ResNet50 from {config.UNFREEZE_FROM_LAYER} ---")
        if os.path.exists(checkpoint_path):
            model = tf.keras.models.load_model(checkpoint_path)
        unfrozen = unfreeze_resnet_top_blocks(model, unfreeze_from=config.UNFREEZE_FROM_LAYER)
        print(f"Unfrozen {unfrozen} layers (BatchNormalization kept frozen).")

        model.compile(
            optimizer=Adam(learning_rate=args.fine_tune_lr),
            loss=CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING),
            metrics=["accuracy"],
        )
        total_epochs = args.epochs + args.fine_tune_epochs
        ft_kwargs = {
            "validation_data": val_gen,
            "initial_epoch": args.epochs,
            "epochs": total_epochs,
            "callbacks": _make_callbacks(checkpoint_path, patience_es=3, patience_lr=2),
            "class_weight": class_weights,
        }
        if args.steps_per_epoch:
            ft_kwargs["steps_per_epoch"] = args.steps_per_epoch
        if args.val_steps:
            ft_kwargs["validation_steps"] = args.val_steps

        history2 = model.fit(train_gen, **ft_kwargs)

    best_model = tf.keras.models.load_model(checkpoint_path) if os.path.exists(checkpoint_path) else model
    best_model.save(checkpoint_h5_path)
    model.save(final_path)

    metadata = {
        "model_architecture": args.model,
        "output_name": output_name,
        "preprocess_mode": preprocess_mode,
        "use_clahe": use_clahe,
        "img_size": list(config.IMG_SIZE),
        "class_names": list(config.CLASS_NAMES),
        "balance_mode": args.balance_mode,
        "label_smoothing": config.LABEL_SMOOTHING,
    }
    for saved in (checkpoint_path, checkpoint_h5_path, final_path):
        save_model_metadata(saved, metadata)

    print(f"\nSaved best .h5 model -> {checkpoint_h5_path}")
    print(f"Saved final model -> {final_path}")

    merged_hist = _merge_histories(history1, history2)
    hist_df = pd.DataFrame(merged_hist)
    csv_path = os.path.join(config.REPORTS_DIR, f"{output_name}_history.csv")
    hist_df.to_csv(csv_path, index=False)
    print(f"Saved training history -> {csv_path}")

    plot_history(merged_hist, output_name)
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
