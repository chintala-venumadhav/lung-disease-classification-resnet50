"""
resnet_model.py
----------------
Transfer learning using ResNet50 pretrained on ImageNet.
We freeze the pretrained base and train only a new classification head
(fast and works well with a moderately sized medical imaging dataset).
"""

from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50


def build_resnet_model(input_shape=(224, 224, 3), num_classes=4, fine_tune=False):
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape
    )

    # Freeze the pretrained convolutional base so we don't destroy the
    # ImageNet-learned features during initial training.
    base_model.trainable = fine_tune

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="ResNet50_TransferLearning")
    return model
