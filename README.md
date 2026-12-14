# Detector de expresiones faciales

Proyecto local que adapta MobileNetV2 con FER2013 y ofrece una interfaz web
sencilla para estimar expresiones visibles en fotos. Clasifica siete etiquetas:
enojo, disgusto, miedo, alegría, tristeza, sorpresa y neutral.

## Ejecutar la aplicación

El repositorio incluye `models/emotion_model.keras`, así que no necesitas Kaggle,
el dataset ni entrenar el modelo para iniciar la interfaz. Desde PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

La galería de ejemplos usa el dataset local FER2013. Si no está descargado, la
interfaz sigue funcionando para subir fotos, pero muestra un aviso en lugar de
la galería.

## Reentrenar el modelo

Para descargar FER2013, configura `KAGGLE_USERNAME` y `KAGGLE_KEY` en `.env` y
ejecuta en PowerShell:
```powershell
python -m pip install kaggle
$env:KAGGLE_USERNAME = (Get-Content .env | Where-Object { $_ -match '^KAGGLE_USERNAME=' }) -replace '^KAGGLE_USERNAME=', ''
$env:KAGGLE_KEY = (Get-Content .env | Where-Object { $_ -match '^KAGGLE_KEY=' }) -replace '^KAGGLE_KEY=', ''
kaggle datasets download ashishpatel26/facial-expression-recognitionferchallenge -p data --unzip
```

Instala las dependencias con los comandos anteriores y ejecuta `python train.py`.
El primer entrenamiento descarga los pesos públicos de MobileNetV2 preentrenados
en ImageNet. Usa `Training`, selecciona el mejor modelo con `PublicTest` y reserva
`PrivateTest` para la evaluación final. Puedes reducir las épocas para una prueba
rápida: `python train.py --epochs 5 --finetune-epochs 1 --batch-size 128`.

La versión incluida obtuvo 57,2 % de exactitud en `PrivateTest` promediando las
predicciones de la foto original y su reflejo horizontal. Los resultados pueden
variar al reentrenar; las métricas están en `models/metrics.json`.

## Alcance y limitaciones

El modelo predice etiquetas de expresión facial; no puede determinar el estado
emocional real de una persona. La precisión puede variar según la calidad de la
foto, la iluminación, el ángulo y la diversidad de los datos. No uses estas
predicciones para decisiones importantes sobre personas.

El dataset descargado indica licencia `copyright-authors`. Revisa sus condiciones
antes de redistribuirlo o usarlo fuera de este proyecto, y cita el trabajo
original de FER2013 si corresponde. `.env` y `data/` están excluidos de Git para
proteger las credenciales y evitar subir el dataset. El modelo entrenado sí se
incluye en `models/`; revisa también las condiciones del dataset antes de
redistribuir públicamente esos pesos.
"# reconocimiento-de-emociones" 
