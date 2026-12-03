# Detección de fraude en tarjetas de crédito

Pipeline reproducible para detectar transacciones fraudulentas en el dataset *Credit Card Fraud Detection* (ULB Machine Learning Group, Kaggle). Incluye partición sin fugas, balanceo de clases solo en entrenamiento, cuatro modelos más una línea base, tracking con MLflow, exportación a ONNX y joblib, explicabilidad con SHAP y una auditoría final de los experimentos.

## Estructura

```text
fraud/
├── data/
│   ├── raw/                  # creditcard.csv (no se versiona: ~150 MB)
│   └── processed/            # train/val/test en Parquet + split_manifest.json (hashes)
├── notebooks/
│   ├── 01_fraud_detection_pipeline.ipynb      # edición en español
│   └── 01_fraud_detection_pipeline_eng.ipynb  # misma pipeline, edición en inglés técnico
├── src/                      # lógica reutilizable; el notebook solo orquesta
│   ├── config.py             # rutas, semilla (42) y parámetros del experimento
│   ├── logging_utils.py      # logging a consola + logs/*.log, medición por etapa
│   ├── hardware.py           # detección GPU/CPU y dispositivo por familia de modelo
│   ├── data.py               # carga (CSV o sintético), versión, duplicados, grupos, particiones
│   ├── features.py           # ingeniería de variables sin estado
│   ├── eda.py                # tablas y gráficos exploratorios con intervalos
│   ├── preprocessing.py      # ColumnTransformer
│   ├── models.py             # registro escalable de modelos y pipelines imblearn
│   ├── leakage.py            # pruebas automáticas de fuga de datos
│   ├── training.py           # entrenamiento, evaluación y registro por modelo
│   ├── evaluation.py         # métricas, umbral, bootstrap, calibración, subgrupos
│   ├── export.py             # ONNX (validado con onnxruntime) y joblib
│   ├── mlflow_utils.py       # setup local, registro de modelos y auditoría
│   ├── interpretability.py   # SHAP (TreeExplainer / LinearExplainer)
│   ├── viz.py                # paleta validada y estilo de gráficos
│   ├── i18n.py               # idioma de las salidas (es / en): columnas, gráficos y logs
│   └── utils.py              # semillas, versiones, hashes
├── models/                   # <modelo>/model.onnx, model.joblib, decision_threshold.json y MODEL_CARD.md
│   └── en/                   # lo mismo para la edición en inglés
├── logs/                     # fraud_<fecha>.log
├── mlruns/                   # tracking local de MLflow (mlflow.db + artifacts/)
├── reports/figures/          # gráficos del EDA, la evaluación y SHAP (en/ para la edición en inglés)
├── requirements.txt          # dependencias directas fijadas
└── requirements-lock.txt     # entorno completo (pip freeze)
```

## Instalación

Verificado con Python 3.13 en Windows 11.

```bash
cd exercises/fraud
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Para reproducir el entorno exacto, incluidas las dependencias transitivas, usa `pip install -r requirements-lock.txt`.

## Datos

1. Descarga `creditcard.csv` de <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> y colócalo en `data/raw/`.
2. Si está en otra ruta, define `FRAUD_DATA_PATH=/ruta/a/creditcard.csv`.
3. Sin el archivo, el notebook genera un dataset **sintético** con el mismo esquema (`FRAUD_DATA_SOURCE=auto`, valor por defecto). Sirve solo para probar el código: sus métricas no dicen nada del problema real.

Versión verificada: SHA-256 del archivo `76274b69…51a89`, versión de contenido `7649ec4b2fc7`.

## Ejecución

Un solo comando reproduce todas las cifras desde cero:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_fraud_detection_pipeline.ipynb
```

También puedes ejecutarlo celda por celda en Jupyter o VS Code, con el kernel del `.venv`.

**Edición en inglés.** `notebooks/01_fraud_detection_pipeline_eng.ipynb` es la misma pipeline en inglés técnico: Markdown, comentarios, tablas, gráficos y mensajes de log. Llama a `set_language("en")` (`src/i18n.py`), que solo cambia los textos; con la misma semilla y los mismos datos, las cifras coinciden con la edición en español. Para que las dos ediciones convivan, registra en su propio experimento de MLflow (`credit-card-fraud-detection-en`) y escribe modelos y figuras en `models/en/` y `reports/figures/en/`:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_fraud_detection_pipeline_eng.ipynb
```

Variables de entorno opcionales:

| Variable | Valores | Efecto |
|---|---|---|
| `FRAUD_DATA_PATH` | ruta | CSV alternativo |
| `FRAUD_DATA_SOURCE` | `auto` / `kaggle` / `synthetic` | origen de los datos |
| `FRAUD_MLFLOW_BACKEND` | `sqlite` / `file` | backend de MLflow |

## MLflow

El tracking queda dentro de `mlruns/`: metadatos en `mlruns/mlflow.db` (SQLite) y artefactos en `mlruns/artifacts/`. Desde MLflow 3.x el backend de solo archivos (`./mlruns`) está en modo mantenimiento y lanza una excepción por defecto; si lo necesitas, usa `FRAUD_MLFLOW_BACKEND=file`, que activa `MLFLOW_ALLOW_FILE_STORE=true`.

Para abrir la interfaz, desde `exercises/fraud/` con el entorno activo:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

Luego abre <http://127.0.0.1:5000> y entra al experimento `credit-card-fraud-detection` (o `credit-card-fraud-detection-en`, el de la edición en inglés).

> Si Windows bloquea `mlflow.exe` (Smart App Control o una política de control de aplicaciones), usa el mismo comando como módulo: `python -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000`. Lo mismo aplica a `jupyter nbconvert`, que se puede ejecutar como `python -m nbconvert`.

Cada run guarda:

- Etiquetas de entorno: CPU/GPU, versiones de librerías, versión de datos, commit, `git_dirty` (cambios sin confirmar) y `code.src_sha256` (hash del código de `src/`). Los `.py` de `src/` se guardan como artefacto en `code/src/`.
- Hiperparámetros, el tipo de puntuación (`logit` o `probability`) y el umbral elegido en `val`, en su escala y en probabilidad.
- Las 7 métricas en `train`, `val` y `test`: PR-AUC, ROC-AUC, F1, precisión, recall, especificidad y MCC. Se agregan FPR, Brier y precisión a recall ≥ 80 %.
- Matrices de confusión en PNG y JSON por partición.
- El modelo en ONNX, joblib y formato nativo de MLflow (su *pyfunc* devuelve `predict_proba`).
- `model_files/decision_threshold.json`: la regla de decisión. `predict()` y la salida `label` de ONNX cortan en 0,5; para decidir, compara `probabilities[:, 1]` con `threshold_probability`.

El run del mejor modelo guarda además los intervalos bootstrap, las comparaciones pareadas, la calibración, los subgrupos, las gráficas SHAP y la model card.

## GPU

El notebook detecta la GPU con `nvidia-smi` y prueba LightGBM con `device='gpu'`. Si falla, usa CPU y deja el motivo en el log. El wheel de LightGBM en PyPI **no** incluye soporte GPU; para activarlo hay que compilar LightGBM con OpenCL (`-DUSE_GPU=1`) o CUDA (`-DUSE_CUDA=1`), siguiendo la [guía de instalación oficial](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html). Con unas 200 000 filas y 33 variables, la CPU ya entrena LightGBM en segundos. Ten en cuenta que GPU y CPU pueden dar resultados ligeramente distintos.

**Determinismo.** LightGBM usa `deterministic=True` y `force_col_wise=True`, y todos los estimadores reciben `random_state=42`. Aun así, LightGBM y el bosque aleatorio (`n_jobs=-1`) pueden variar en los últimos decimales si cambia el número de hilos (otra máquina u otra configuración de CPU). Para reproducir bit a bit, fija el número de hilos (`OMP_NUM_THREADS` y `n_jobs`).

## Decisiones de diseño

- **Pregunta predictiva**, con PR-AUC como métrica principal (0,17 % de fraude). La línea base es la regresión logística, y `dummy_prior` es el piso sin información.
- **Duplicados exactos eliminados antes de partir**, para que una misma fila no quede en `train` y en `test`.
- **Partición estratificada por grupos de casi duplicados**: filas con las mismas `V1`-`V28` y `Amount` pero distinto `Time` (el mismo cargo repetido) caen siempre en la misma partición. Es la mejor aproximación disponible a partir por tarjeta.
- **Ranking por logit** cuando el modelo tiene `decision_function` (regresión logística y LightGBM ≥ 4.7): `predict_proba` satura en 1,0 y los empates bajan la PR-AUC. La probabilidad se usa para Brier, calibración y el umbral publicado.
- **EDA solo sobre `train`**, para que `test` siga siendo una evaluación independiente.
- **Balanceo dentro de `imblearn.Pipeline`**: SMOTE y el submuestreo se aplican solo en `fit`. Los modelos exportados no incluyen *samplers*.
- **Selección y umbral con `val`**; `test` se abre una vez, después de fijar la selección.
- **Intervalos bootstrap estratificados**, comparación pareada con la línea base y un **chequeo temporal** (pasado a futuro) para medir el optimismo de la partición aleatoria.

## Límites

`V1`-`V28` son componentes PCA que el proveedor ajustó con todo el dataset. Son dos días de 2013, sin identificador de tarjeta ni atributos protegidos, y las probabilidades no están calibradas. SMOTE interpola banderas binarias y la hora cíclica, así que genera puntos sintéticos irreales en esas variables. El detalle está en la sección 12 del notebook y en `models/MODEL_CARD.md` (`models/en/MODEL_CARD.md` en inglés).
