import csv
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf

from emotion_model import IMAGE_SIZE, LABELS, MODEL_PATH


ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "data" / "fer2013" / "fer2013" / "fer2013.csv"
EXAMPLE_COUNT = len(LABELS)


@st.cache_resource
def load_model() -> tf.keras.Model:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo en {MODEL_PATH}. Ejecuta primero `python train.py`."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"No se pudo cargar el detector facial: {cascade_path}")
    return detector


@st.cache_data(show_spinner=False)
def load_reference_examples() -> list[tuple[int, np.ndarray]]:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            "No se encontró FER2013. Descarga el dataset para mostrar los ejemplos."
        )

    examples: dict[int, np.ndarray] = {}
    with DATASET_PATH.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"emotion", "pixels", "Usage"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"El CSV debe contener las columnas {sorted(required_columns)}."
            )

        for row_number, row in enumerate(reader, start=2):
            if row["Usage"] != "PublicTest":
                continue

            class_index = int(row["emotion"])
            if not 0 <= class_index < len(LABELS):
                raise ValueError(
                    f"Etiqueta fuera de rango en la fila {row_number}: {class_index}."
                )
            if class_index in examples:
                continue

            pixels = np.fromstring(row["pixels"], sep=" ", dtype=np.uint8)
            if pixels.size != IMAGE_SIZE * IMAGE_SIZE:
                raise ValueError(
                    f"La fila {row_number} no contiene una imagen "
                    f"{IMAGE_SIZE}x{IMAGE_SIZE}."
                )

            examples[class_index] = pixels.reshape(IMAGE_SIZE, IMAGE_SIZE)
            if len(examples) == EXAMPLE_COUNT:
                break

    missing_labels = set(range(EXAMPLE_COUNT)) - examples.keys()
    if missing_labels:
        raise ValueError(
            "Faltan ejemplos en PublicTest para: "
            + ", ".join(LABELS[index] for index in sorted(missing_labels))
        )

    return [(index, examples[index]) for index in range(EXAMPLE_COUNT)]


def main() -> None:
    st.set_page_config(page_title="Expresiones faciales", page_icon="🙂")
    st.markdown(
        """
        <style>
        .stApp {
            background: #f7f8f6;
            color: #202821;
        }
        .block-container {
            max-width: 1080px;
            padding: 3.25rem 2rem 4rem;
        }
        h1, h2, h3 {
            color: #202821;
            letter-spacing: -0.035em;
        }
        .hero {
            padding: 0.3rem 0 1.4rem;
        }
        .eyebrow {
            color: #52745f;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 0.8rem;
        }
        .hero h1 {
            font-size: clamp(2.5rem, 6vw, 4.2rem);
            line-height: 1.02;
            margin: 0;
        }
        p {
            color: #202821;
        }
        .st-emotion-cache-1yq2l4y{
            color: #202821;
        }
        .st-emotion-cache-1k7n5f1 p{
            color: #202821;
        }
        .hero p {
            color: #000000;
            font-size: 1.08rem;
            line-height: 1.65;
            margin: 1rem 0 0;
            max-width: 670px;
        }
        .section-heading {
            margin: 2rem 0 0.3rem;
        }
        .section-note {
            color: #778078;
            margin: 0 0 1rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #ffffff;
            border: 1px dashed #b6c4b8;
            border-radius: 16px;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #52745f;
        }
        [data-testid="stImage"] img {
            border-radius: 12px;
        }
        [data-testid="stCaptionContainer"] {
            color: #69736b;
        }
        [data-testid="stProgress"] > div > div {
            background-color: #52745f;
        }
        hr {
            border-color: #e4e9e3;
            margin: 2rem 0;
        }
        </style>
        <header class="hero">
            <div class="eyebrow">Visión artificial · FER2013</div>
            <h1>Una foto.<br>Una expresión.</h1>
            <p>
                Sube una imagen para explorar qué expresión visible reconoce
                el modelo. El análisis se procesa localmente.
            </p>
        </header>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Analiza una foto")
    uploaded_file = st.file_uploader(
        "Arrastra una imagen aquí o selecciónala desde tu dispositivo",
        type=("jpg", "jpeg", "png"),
        help="Formatos JPG y PNG.",
    )

    if uploaded_file is not None:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            st.error("No se pudo abrir la imagen. Prueba con un archivo JPG o PNG válido.")
        else:
            image_array = np.asarray(image)
            detector = load_face_detector()
            gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            faces = detector.detectMultiScale(
                gray_image,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )

            st.markdown("---")
            st.markdown("### Resultado del análisis")
            if len(faces) == 0:
                st.image(image, caption="Imagen subida", width="stretch")
                st.info("No se detectaron rostros frontales en esta imagen.")
            else:
                face_images = []
                for x, y, width, height in faces:
                    face = gray_image[y : y + height, x : x + width]
                    face = cv2.resize(
                        face,
                        (IMAGE_SIZE, IMAGE_SIZE),
                        interpolation=cv2.INTER_AREA,
                    )
                    face_images.append(face)

                model = load_model()
                face_batch = np.asarray(face_images, dtype=np.uint8)[..., np.newaxis]
                original_scores = model.predict(face_batch, verbose=0)
                flipped_scores = model.predict(
                    np.flip(face_batch, axis=2).copy(),
                    verbose=0,
                )
                predictions = (original_scores + flipped_scores) / 2

                annotated_image = image_array.copy()
                for (x, y, width, height), scores in zip(faces, predictions):
                    class_index = int(np.argmax(scores))
                    label = f"{LABELS[class_index]} {scores[class_index]:.0%}"
                    cv2.rectangle(
                        annotated_image,
                        (x, y),
                        (x + width, y + height),
                        (30, 180, 90),
                        2,
                    )
                    cv2.putText(
                        annotated_image,
                        label,
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (30, 180, 90),
                        2,
                        cv2.LINE_AA,
                    )

                result_column, summary_column = st.columns([1.35, 1])
                with result_column:
                    st.image(
                        annotated_image,
                        caption="Rostros y expresiones estimadas",
                        width="stretch",
                    )
                with summary_column:
                    st.markdown("#### Lecturas del modelo")
                    for face_number, scores in enumerate(predictions, start=1):
                        class_index = int(np.argmax(scores))
                        with st.container(border=True):
                            st.write(
                                f"Rostro {face_number} · **{LABELS[class_index]}**"
                            )
                            st.progress(
                                float(scores[class_index]),
                                text=f"Probabilidad estimada: {scores[class_index]:.1%}",
                            )

    st.markdown("---")
    st.markdown(
        '<div class="section-heading"><h2>Ejemplos de expresiones</h2></div>'
        '<p class="section-note">Muestras del conjunto FER2013, como referencia visual.</p>',
        unsafe_allow_html=True,
    )

    try:
        reference_examples = load_reference_examples()
    except FileNotFoundError as error:
        st.info(str(error))
    else:
        for row_start in range(0, len(reference_examples), 4):
            example_columns = st.columns(4)
            for column, (class_index, pixels) in zip(
                example_columns,
                reference_examples[row_start : row_start + 4],
            ):
                with column:
                    st.image(
                        pixels,
                        caption=LABELS[class_index],
                        width="stretch",
                        clamp=True,
                    )

    st.caption(
        "Los ejemplos son imágenes etiquetadas del dataset, no resultados del modelo. "
        "Una expresión facial no determina por sí sola cómo se siente una persona."
    )


if __name__ == "__main__":
    main()
