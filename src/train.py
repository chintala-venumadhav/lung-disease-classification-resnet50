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
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

try:
    from sklearn.utils.class_weight import compute_class_weight
except ImportError:
    compute_class_weight = None

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models.cnn_model import build_cnn_model
from models.resnet_model import build_resnet_model
from models.densenet_model import build_densenet_model


def get_data_generators():

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_test_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    train_gen = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=True,
        seed=config.SEED,
    )

    val_gen = val_test_datagen.flow_from_directory(
        config.VAL_DIR,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=False,
    )

    return train_gen, val_gen


def calculate_class_weights(train_gen):

    classes = train_gen.classes
    class_ids = np.unique(classes)

    if compute_class_weight is not None:
        weights = compute_class_weight(
            class_weight="balanced",
            classes=class_ids,
            y=classes
        )
    else:
        counts = np.array([np.sum(classes == c) for c in class_ids], dtype=np.float64)
        weights = len(classes) / (len(class_ids) * counts)

    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in zip(class_ids, weights)
    }

    print("\nClass weights:")

    for class_id, weight in class_weights.items():
        print(
            f"  {config.CLASS_NAMES[class_id]}: {weight:.3f}"
        )

    return class_weights


def build_model(model_name):

    input_shape = (
        *config.IMG_SIZE,
        config.IMG_CHANNELS
    )

    if model_name == "cnn":
        return build_cnn_model(
            input_shape,
            config.NUM_CLASSES
        )

    elif model_name == "resnet50":
        return build_resnet_model(
            input_shape,
            config.NUM_CLASSES
        )

    elif model_name == "densenet121":
        return build_densenet_model(
            input_shape,
            config.NUM_CLASSES
        )

    else:
        raise ValueError(
            f"Unknown model name: {model_name}"
        )


def plot_history(history, model_name):

    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    axes[0].plot(
        history.history["accuracy"],
        label="Train Accuracy"
    )

    axes[0].plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[0].set_title(
        f"{model_name} - Accuracy"
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(
        history.history["loss"],
        label="Train Loss"
    )

    axes[1].plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    axes[1].set_title(
        f"{model_name} - Loss"
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()

    out_path = os.path.join(
        config.PLOTS_DIR,
        f"{model_name}_accuracy_loss.png"
    )

    plt.savefig(out_path)
    plt.close()

    print(
        f"Saved training curves -> {out_path}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="cnn",
        choices=[
            "cnn",
            "resnet50",
            "densenet121"
        ]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--initial-epoch",
        type=int,
        default=0
    )

    args = parser.parse_args()

    os.makedirs(
        config.SAVED_MODELS_DIR,
        exist_ok=True
    )

    os.makedirs(
        config.REPORTS_DIR,
        exist_ok=True
    )

    print(
        f"Building data generators from: "
        f"{config.TRAIN_DIR} / {config.VAL_DIR}"
    )

    train_gen, val_gen = get_data_generators()

    print(
        f"Classes found: {train_gen.class_indices}"
    )

    class_weights = calculate_class_weights(
        train_gen
    )

    checkpoint_path = os.path.join(
        config.SAVED_MODELS_DIR,
        f"{args.model}_best.keras"
    )
    checkpoint_h5_path = os.path.join(
        config.SAVED_MODELS_DIR,
        f"{args.model}_best.h5"
    )

    if args.resume and os.path.exists(checkpoint_path):

        print(
            f"\nLoading saved model:"
            f"\n{checkpoint_path}"
        )

        model = tf.keras.models.load_model(
            checkpoint_path
        )

        model.compile(
            optimizer=Adam(
                learning_rate=config.LEARNING_RATE
            ),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

    else:

        print(
            f"\nBuilding model: {args.model}"
        )

        model = build_model(args.model)

        model.compile(
            optimizer=Adam(
                learning_rate=config.LEARNING_RATE
            ),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

    model.summary()

    callbacks = [

        ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),
    ]

    print("\nStarting training...\n")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        initial_epoch=args.initial_epoch,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights
    )

    final_path = os.path.join(
        config.SAVED_MODELS_DIR,
        f"{args.model}_final.h5"
    )

    best_model = tf.keras.models.load_model(checkpoint_path) if os.path.exists(checkpoint_path) else model
    best_model.save(checkpoint_h5_path)
    model.save(final_path)

    print(
        f"\nSaved best .h5 model -> {checkpoint_h5_path}"
    )

    print(
        f"\nSaved final model -> {final_path}"
    )

    hist_df = pd.DataFrame(
        history.history
    )

    csv_path = os.path.join(
        config.REPORTS_DIR,
        f"{args.model}_history.csv"
    )

    hist_df.to_csv(
        csv_path,
        index=False
    )

    print(
        f"Saved training history -> {csv_path}"
    )

    plot_history(
        history,
        args.model
    )

    print("\nTraining complete.")

    print(
        f"Best checkpoint: {checkpoint_path}"
    )

    print(
        f"Final model: {final_path}"
    )


if __name__ == "__main__":
    main()