import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from emotion_model import IMAGE_SIZE, LABELS, MODEL_PATH, build_model


ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "data" / "fer2013" / "fer2013" / "fer2013.csv"
SPLITS = ("Training", "PublicTest", "PrivateTest")
BACKBONE_NAME = "mobilenetv2_1.00_96"


def load_dataset(
    csv_path: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"No se encontró FER2013 en {csv_path}. "
            "Descarga el dataset de Kaggle y vuelve a intentar."
        )

    images_by_split: dict[str, list[np.ndarray]] = {split: [] for split in SPLITS}
    labels_by_split: dict[str, list[int]] = {split: [] for split in SPLITS}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"emotion", "pixels", "Usage"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"El CSV debe contener las columnas {sorted(required_columns)}."
            )

        for row_number, row in enumerate(reader, start=2):
            split = row["Usage"]
            if split not in images_by_split:
                raise ValueError(
                    f"Partición desconocida en la fila {row_number}: {split!r}."
                )

            label = int(row["emotion"])
            if not 0 <= label < len(LABELS):
                raise ValueError(
                    f"Etiqueta fuera de rango en la fila {row_number}: {label}."
                )

            pixels = np.fromstring(row["pixels"], sep=" ", dtype=np.uint8)
            if pixels.size != IMAGE_SIZE * IMAGE_SIZE:
                raise ValueError(
                    f"La fila {row_number} no contiene una imagen "
                    f"{IMAGE_SIZE}x{IMAGE_SIZE}."
                )

            images_by_split[split].append(pixels)
            labels_by_split[split].append(label)

    dataset: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in SPLITS:
        if not images_by_split[split]:
            raise ValueError(f"La partición {split!r} está vacía.")
        images = np.stack(images_by_split[split]).reshape(
            -1, IMAGE_SIZE, IMAGE_SIZE, 1
        )
        labels = np.asarray(labels_by_split[split], dtype=np.int64)
        dataset[split] = images, labels
        print(f"{split}: {len(labels):,} imágenes")

    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena MobileNetV2 con transferencia de aprendizaje y FER2013."
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def callbacks(patience: int) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
    ]


def make_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    *,
    training: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(min(len(labels), 10_000), seed=42)
        dataset = dataset.batch(batch_size)
        dataset = dataset.map(
            lambda batch, targets: (
                tf.image.random_flip_left_right(batch),
                targets,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        dataset = dataset.batch(batch_size)
    return dataset.prefetch(tf.data.AUTOTUNE)


def extract_features(
    feature_model: tf.keras.Model,
    images: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    dataset = tf.data.Dataset.from_tensor_slices(images).batch(batch_size)
    return feature_model.predict(dataset, verbose=0)


def configure_fine_tuning(backbone: tf.keras.Model, trainable_tail: int) -> None:
    backbone.trainable = True
    for layer in backbone.layers[:-trainable_tail]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def predict_with_flip_tta(
    model: tf.keras.Model,
    images: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    original_scores = model.predict(images, batch_size=batch_size, verbose=0)
    flipped_images = np.flip(images, axis=2).copy()
    flipped_scores = model.predict(flipped_images, batch_size=batch_size, verbose=0)
    return (original_scores + flipped_scores) / 2


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.finetune_epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs, finetune-epochs y batch-size deben ser mayores que cero.")

    tf.keras.utils.set_random_seed(42)
    dataset = load_dataset(DATASET_PATH)
    train_images, train_labels = dataset["Training"]
    validation_images, validation_labels = dataset["PublicTest"]
    test_images, test_labels = dataset["PrivateTest"]

    model = build_model()
    backbone = model.get_layer(BACKBONE_NAME)
    feature_model = tf.keras.Model(
        model.input,
        model.get_layer("global_features").output,
    )
    train_features = extract_features(feature_model, train_images, args.batch_size)
    validation_features = extract_features(
        feature_model,
        validation_images,
        args.batch_size,
    )

    feature_input = tf.keras.Input(shape=(train_features.shape[1],))
    x = model.get_layer("emotion_dense")(feature_input)
    x = model.get_layer("emotion_norm")(x)
    x = model.get_layer("emotion_dropout")(x)
    feature_output = model.get_layer("emotion_output")(x)
    head_model = tf.keras.Model(feature_input, feature_output)
    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    head_history = head_model.fit(
        train_features,
        train_labels,
        validation_data=(validation_features, validation_labels),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks(patience=8),
        verbose=2,
    )

    best_validation_accuracy = float(max(head_history.history["val_accuracy"]))
    best_weights = model.get_weights()
    train_data = make_dataset(
        train_images,
        train_labels,
        min(args.batch_size, 64),
        training=True,
    )
    validation_data = make_dataset(
        validation_images,
        validation_labels,
        min(args.batch_size, 128),
    )

    configure_fine_tuning(backbone, trainable_tail=30)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    first_finetune = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.finetune_epochs,
        shuffle=False,
        callbacks=callbacks(patience=2),
        verbose=2,
    )
    first_finetune_accuracy = float(max(first_finetune.history["val_accuracy"]))
    if first_finetune_accuracy >= best_validation_accuracy:
        best_validation_accuracy = first_finetune_accuracy
        best_weights = model.get_weights()

    configure_fine_tuning(backbone, trainable_tail=50)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-6),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    second_finetune = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.finetune_epochs,
        shuffle=False,
        callbacks=callbacks(patience=2),
        verbose=2,
    )
    second_finetune_accuracy = float(max(second_finetune.history["val_accuracy"]))
    if second_finetune_accuracy >= best_validation_accuracy:
        best_validation_accuracy = second_finetune_accuracy
        best_weights = model.get_weights()
    else:
        model.set_weights(best_weights)

    validation_scores = predict_with_flip_tta(
        model,
        validation_images,
        args.batch_size,
    )
    validation_accuracy_tta = float(
        np.mean(validation_scores.argmax(axis=1) == validation_labels)
    )
    test_scores = predict_with_flip_tta(model, test_images, args.batch_size)
    test_accuracy = float(np.mean(test_scores.argmax(axis=1) == test_labels))
    test_loss = float(
        tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(test_labels, test_scores)
        ).numpy()
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    metrics_path = MODEL_PATH.parent / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "labels": LABELS,
                "backbone": "MobileNetV2 ImageNet",
                "head_best_validation_accuracy": float(
                    max(head_history.history["val_accuracy"])
                ),
                "best_validation_accuracy_single_view": best_validation_accuracy,
                "validation_accuracy_flip_tta": validation_accuracy_tta,
                "test_loss_flip_tta": test_loss,
                "test_accuracy_flip_tta": test_accuracy,
                "test_time_augmentation": "original_and_horizontal_flip",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Exactitud en PublicTest con TTA: {validation_accuracy_tta:.1%}")
    print(f"Exactitud en PrivateTest con TTA: {test_accuracy:.1%}")


if __name__ == "__main__":
    main()
