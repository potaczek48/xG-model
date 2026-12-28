from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi.responses import FileResponse

from src.api.parser import parse_shot_description
from src.api.schemas import ShotFeatures, ShotTextRequest, XGResponse
from src.ml.explain import explain_single_shot
from src.ml.features import (
    BOOL_FEATURES,
    FEATURE_COLS,
    GOAL_X,
    GOAL_Y,
    compute_shot_angle,
)

MODEL_PATH = Path("models/xg_lgbm.joblib")
UI_PATH = Path(__file__).parent / "web" / "xg-estimator.html"

model = None
explainer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, explainer
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Nie znaleziono modelu pod ścieżką: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model.named_steps["model"])
    yield


app = FastAPI(title="StatsBomb xG API", version="1.0.0", lifespan=lifespan)


def predict_from_features(features: ShotFeatures) -> XGResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model nie został załadowany.")

    row = features.model_dump()
    x_arr = np.array([row["x"]], dtype=float)
    y_arr = np.array([row["y"]], dtype=float)

    distance = float(np.sqrt((GOAL_X - x_arr[0]) ** 2 + (GOAL_Y - y_arr[0]) ** 2))
    angle = float(compute_shot_angle(x_arr, y_arr)[0])

    row["distance"] = distance
    row["angle"] = angle
    for col in BOOL_FEATURES:
        row[col] = int(row[col])

    X_df = pd.DataFrame([row])[FEATURE_COLS]
    xg = float(model.predict_proba(X_df)[:, 1][0])

    top_factors = explain_single_shot(model, X_df, explainer=explainer, top_k=3)

    return XGResponse(
        xg=round(xg, 4),
        distance=round(distance, 2),
        angle_deg=round(float(np.degrees(angle)), 2),
        top_factors=top_factors,
        parsed_features=features,
    )
     
@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(UI_PATH)

@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=XGResponse)
def predict(features: ShotFeatures) -> XGResponse:
    return predict_from_features(features)


@app.post("/predict-text", response_model=XGResponse)
def predict_text(req: ShotTextRequest) -> XGResponse:
    try:
        features = parse_shot_description(req.description)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Błąd parsowania LLM: {e}") from e
    return predict_from_features(features)