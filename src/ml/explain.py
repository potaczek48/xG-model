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
) -> list[dict[str, str | float]]:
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

    return [
        {
            "name": feature_names[idx].replace("num__", "").replace("cat__", ""),
            "val": round(float(vals[idx]), 4),
        }
        for idx in top_idx
    ]