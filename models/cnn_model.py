"""
cnn_model.py
------------
A simple custom CNN built from scratch. Good baseline to compare against
the transfer-learning models (ResNet50, DenseNet121).

NOTE: This intentionally does NOT use BatchNormalization. An earlier version
with BatchNorm was tested on a real training run (small batches, few
epochs) and its running statistics failed to converge in time — the model
collapsed to predicting a single class for every validation image (train
accuracy climbed normally, val accuracy stayed stuck exactly at
1/num_classes). Removing BatchNorm fixed it immediately. If you train for
many more epochs on the full dataset, you can safely reintroduce
BatchNormalization layers for a potential accuracy boost.
"""

from tensorflow.keras import layers, models


def build_cnn_model(input_shape=(224, 224, 3), num_classes=4):
    model = models.Sequential(name="Simple_CNN")

    model.add(layers.Input(shape=input_shape))

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(2, 2))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(2, 2))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(2, 2))

    # Block 4
    model.add(layers.Conv2D(256, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(2, 2))

    # Classifier head
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model
