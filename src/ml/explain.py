from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def explain_single_shot(
    pipeline: Pipeline,
    X_df: pd.DataFrame,
    explainer: shap.TreeExplainer | None = None,
    top_k: int = 3,
) -> list[str]:
    """Zwraca listę `top_k` cech o największym bezwzględnym wpływie (SHAP, log-odds) na predykcję."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]

    if explainer is None:
        explainer = shap.TreeExplainer(clf)

    X_transformed = preprocessor.transform(X_df)
    feature_names = preprocessor.get_feature_names_out()

    shap_values = explainer.shap_values(X_transformed)
    # W nowszych wersjach shap dla klasyfikacji binarnej bywa tablica 2D lub lista [klasa_0, klasa_1]
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1])[0]
    else:
        vals = np.asarray(shap_values)[0]

    # Sortujemy po wartości bezwzględnej |SHAP|, malejąco
    top_idx = np.argsort(np.abs(vals))[::-1][:top_k]

    factors: list[str] = []
    for idx in top_idx:
        raw_name = feature_names[idx]
        # Sprzątamy prefiksy ColumnTransformera ("num__", "cat__")
        clean_name = raw_name.replace("num__", "").replace("cat__", "")
        impact = float(vals[idx])
        sign = "+" if impact >= 0 else ""
        factors.append(f"{clean_name}: {sign}{impact:.2f} log-odds")

    return factors