# Model card: lightgbm

- **Run de MLflow:** `adfcd781b1904ab0a8a81f45385ce7eb` (experimento `credit-card-fraud-detection`)
- **Datos:** kaggle_creditcard, versión `7649ec4b2fc7`: 284,807 filas, 283,726 tras eliminar 1081 duplicados exactos
- **Partición:** 70/15/15 estratificada y por grupos de casi duplicados, semilla 42; chequeo temporal en la sección 9
- **Código:** commit `c23b5f1` (cambios sin confirmar: True), hash de `src/` `30b0f77d2f67`
- **Dispositivo de entrenamiento:** LightGBM=cpu, scikit-learn=cpu
- **Uso previsto:** priorizar transacciones para revisión humana. No usar para bloquear automáticamente sin revisión ni como probabilidad calibrada.

## Desempeño en test (umbral: probabilidad 0.844, logit 1.6851; elegido en val)

| Métrica | Valor (IC95 %) |
|---|---|
| pr_auc | 0.855 (IC95 % 0.777-0.929) |
| roc_auc | 0.986 (IC95 % 0.971-0.997) |
| f1 | 0.877 (IC95 % 0.813-0.933) |
| precision | 0.966 (IC95 % 0.918-1.000) |
| recall | 0.803 (IC95 % 0.704-0.887) |
| specificity | 0.99995 (IC95 % 0.99988-1.00000) |
| mcc | 0.881 (IC95 % 0.823-0.934) |

- Alertas en test: 59 de 42,720 transacciones; fraudes detectados 57 de 71.
- Falsos positivos: 2 (0.005 % de las legítimas); fraudes no detectados: 14.
- Frente a la regresión logística (línea base): +0.1598 de PR-AUC (IC95 % +0.0804 a +0.2430).
- Partición temporal: PR-AUC 0.754 (IC95 % 0.637-0.858).

## Límites

- `V1`-`V28` son componentes PCA ajustadas por el proveedor con todo el dataset (fuga menor, no reversible) y no son interpretables.
- Dos días de datos de 2013: no hay evidencia sobre deriva temporal, estacionalidad ni fraude adversarial actual.
- Sin identificador de tarjeta o cliente: no se evaluó fuga por entidad ni se usaron variables de comportamiento.
- Calibración en test: probabilidad media 0.192 % frente a una tasa real de 0.166 % (razón 1.15); en la zona intermedia (p entre 0,1 y 0,9) hay 37 transacciones, con 12.4 fraudes esperados y 4 observados. Recalibrar en `val` antes de interpretar las salidas como probabilidad.
- Variables horarias: el modelo las usa mucho (SHAP), pero quitarlas cambia la PR-AUC en -0.010 (IC95 % -0.028 a +0.003) en val, en +0.037 (IC95 % +0.014 a +0.068) en el val temporal y en +0.012 (IC95 % -0.000 a +0.027) en el test temporal. No hay evidencia de que generalicen; son candidatas a quitarse en la próxima iteración.
- Sin atributos protegidos: la equidad por grupo de personas no es evaluable con estos datos.
- Hiperparámetros fijos razonables, sin búsqueda: el desempeño puede mejorar con ajuste en val o validación cruzada.
- La agrupación por casi duplicados (mismas `V1`-`V28` y `Amount`) solo aproxima la agrupación por tarjeta.
- SMOTE (si el modelo lo usa) interpola banderas binarias y la hora cíclica: genera fraudes sintéticos irreales en esas variables.
- `test` ya había sido abierto por una ejecución de desarrollo descartada (ver la nota de la sección 6): no es estrictamente virgen.
- LightGBM es determinista con `deterministic=True` y el mismo número de hilos; con otro número de hilos las cifras pueden variar levemente.

## Artefactos

- ONNX (`model_files/model.onnx`): entrada, una columna `float32` `[N, 1]` por variable de `src.features.MODEL_FEATURES`. Salidas `label` (con 0,5) y `probabilities`.
- joblib y modelo nativo de MLflow (`skops`; su *pyfunc* devuelve `predict_proba`).
- `model_files/decision_threshold.json` con la regla de decisión.

## Cómo decidir con el umbral

Calcular las variables con `src.features.add_features`, obtener `probabilities[:, 1]` y marcar fraude si es mayor o igual que `threshold_probability`, que está en `decision_threshold.json`. **No** usar la salida `label` de ONNX ni `predict()`: ambas cortan en 0,5. Si el umbral queda por encima de la resolución de `float32` cerca de 1, en ONNX equivale a exigir probabilidad 1. El acuerdo de decisión medido está en `model_files/onnx_validation.json`.
