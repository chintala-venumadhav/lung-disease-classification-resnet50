"""
densenet_model.py
------------------
Transfer learning using DenseNet121 pretrained on ImageNet.
DenseNet121 tends to perform very well on chest X-ray/CT classification
tasks in published research, making it a strong second option to compare
against ResNet50.
"""

from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121


def build_densenet_model(input_shape=(224, 224, 3), num_classes=4, fine_tune=False):
    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape
    )

    base_model.trainable = fine_tune

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="DenseNet121_TransferLearning")
    return model
