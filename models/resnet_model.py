"""
resnet_model.py
----------------
Transfer learning using ResNet50 pretrained on ImageNet.
Supports frozen head training as well as controlled fine-tuning of top
convolutional blocks (keeping BatchNormalization layers frozen for stability).
"""

from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50


def unfreeze_resnet_top_blocks(model, unfreeze_from="conv5_block1_out"):
    """
    Unfreeze top ResNet50 residual blocks starting from `unfreeze_from`,
    keeping BatchNormalization layers frozen to preserve ImageNet running stats.
    """
    base_model = None
    for layer in model.layers:
        if "resnet50" in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not locate ResNet50 base layer inside model.")

    base_model.trainable = True
    unfreeze = False
    unfrozen_count = 0

    for layer in base_model.layers:
        if layer.name == unfreeze_from:
            unfreeze = True
        if unfreeze and not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
            unfrozen_count += 1
        else:
            layer.trainable = False

    return unfrozen_count


def build_resnet_model(
    input_shape=(224, 224, 3),
    num_classes=4,
    fine_tune=False,
    unfreeze_from="conv5_block1_out",
    dropout_rate=0.4,
):
    """Build the ResNet50 transfer-learning classification model."""
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )

    # Freeze the pretrained convolutional base during initial head warmup
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="ResNet50_TransferLearning")

    if fine_tune:
        unfreeze_resnet_top_blocks(model, unfreeze_from=unfreeze_from)

    return model
