from pathlib import Path

import tensorflow as tf


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "emotion_model.keras"
LABELS = (
    "Enojo",
    "Disgusto",
    "Miedo",
    "Alegría",
    "Tristeza",
    "Sorpresa",
    "Neutral",
)
IMAGE_SIZE = 48


def build_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))
    resized = tf.keras.layers.Resizing(
        96,
        96,
        interpolation="bilinear",
        name="resize_for_mobilenet",
    )(inputs)
    rgb = tf.keras.layers.Concatenate(name="grayscale_to_rgb")(
        [resized, resized, resized]
    )
    normalized = tf.keras.layers.Rescaling(
        1 / 127.5,
        offset=-1,
        name="mobilenet_normalization",
    )(rgb)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(96, 96, 3),
    )
    backbone.trainable = False
    spatial_features = backbone(normalized, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_features")(
        spatial_features
    )
    x = tf.keras.layers.Dense(256, activation="relu", name="emotion_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="emotion_norm")(x)
    x = tf.keras.layers.Dropout(0.45, name="emotion_dropout")(x)
    outputs = tf.keras.layers.Dense(
        len(LABELS),
        activation="softmax",
        name="emotion_output",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="fer2013_mobilenet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
