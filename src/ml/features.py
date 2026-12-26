from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

#stale z dokumentacji
GOAL_X = 120.0
GOAL_Y = 40.0
GOAL_LEFT_POST_Y = 36.0
GOAL_RIGHT_POST_Y = 44.0

NUM_FEATURES = ["x", "y", "distance", "angle"]
BOOL_FEATURES = ["under_pressure", "one_on_one", "open_goal", "first_time"]
CAT_FEATURES = ["shot_type", "body_part", "technique", "play_pattern"]
FEATURE_COLS = NUM_FEATURES + BOOL_FEATURES + CAT_FEATURES

TARGET_COL = "is_goal"
BENCHMARK_COL = "xg_statsbomb"
GROUP_COL = "match_id"


def compute_shot_angle(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Kąt widzenia bramki (w radianach) między słupkami (120, 36) a (120, 44)."""
    dx = np.maximum(GOAL_X - x, 1e-6)  # zabezpieczenie przed dzieleniem przez 0
    dy1 = GOAL_LEFT_POST_Y - y
    dy2 = GOAL_RIGHT_POST_Y - y

    # Iloczyn skalarny / kąt między wektorami do obu słupków
    dot = dx * dx + dy1 * dy2
    norm1 = np.sqrt(dx * dx + dy1 * dy1)
    norm2 = np.sqrt(dx * dx + dy2 * dy2)
    cos_angle = np.clip(dot / (norm1 * norm2), -1.0, 1.0)
    return np.arccos(cos_angle)


def load_and_prepare_shots(parquet_path: str = "data/processed/statsbomb_shots.parquet") -> pd.DataFrame:
    """Wczytuje strzały z Parquet, filtruje anomalie i liczy cechy przestrzenne."""
    df = pl.read_parquet(parquet_path)

    # odfiltrowanie kick-off i corner, tak jak przedstawiono w EDA
    if "shot_type" in df.columns:
        df = df.filter(~pl.col("shot_type").is_in(["Corner", "Kick Off"]))

    # wykluczenie konkursu rzutow karnych
    if "period" in df.columns:
        df = df.filter(pl.col("period") != 5)

    # zamiana do pandas zeby mozna bylo zintegrowac ze scikit-learn
    pdf = df.to_pandas()

    # obliczenie cech przestrzennych do regresji logistycznej
    x = pdf["x"].astype(float).to_numpy()
    y = pdf["y"].astype(float).to_numpy()
    pdf["distance"] = np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2)
    pdf["angle"] = compute_shot_angle(x, y)

    #rzutowanie typow
    pdf[BOOL_FEATURES] = pdf[BOOL_FEATURES].astype(int)
    pdf[CAT_FEATURES] = pdf[CAT_FEATURES].astype(str)
    pdf[TARGET_COL] = pdf[TARGET_COL].astype(int)
    return pdf