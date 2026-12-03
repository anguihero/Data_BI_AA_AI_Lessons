"""Preprocesador del modelo (``ColumnTransformer``).

Se ajusta dentro del pipeline, por lo que solo ve ``train``. Todas las
transformaciones elegidas tienen convertidor ONNX.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, StandardScaler

from .data import PCA_COLUMNS
from .features import AMOUNT_FEATURES, FLAG_AND_CYCLIC_FEATURES


def build_preprocessor(
    pca_features: list[str] | None = None,
    amount_features: list[str] | None = None,
    passthrough_features: list[str] | None = None,
) -> ColumnTransformer:
    """Construye el ``ColumnTransformer`` sin ajustar.

    - Componentes PCA (``V1``-``V28``): ``StandardScaler``. Ya están centradas, pero
      sus varianzas difieren mucho; la regresión logística y SMOTE (k vecinos) lo necesitan.
    - ``amount_log``: ``RobustScaler`` (mediana y rango intercuartílico), estable ante atípicos.
    - Banderas y variables cíclicas: sin transformar; ya están en [-1, 1] o {0, 1}.

    Los árboles no necesitan escalado; usar el mismo preprocesador para todos los
    modelos mantiene la comparación limpia y no les afecta.
    """
    return ColumnTransformer(
        transformers=[
            ("pca", StandardScaler(), list(pca_features or PCA_COLUMNS)),
            ("amount", RobustScaler(), list(amount_features or AMOUNT_FEATURES)),
            ("flags_cyclic", "passthrough", list(passthrough_features or FLAG_AND_CYCLIC_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
