from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.features import (
    BENCHMARK_COL,
    BOOL_FEATURES,
    CAT_FEATURES,
    FEATURE_COLS,
    GROUP_COL,
    NUM_FEATURES,
    TARGET_COL,
    load_and_prepare_shots,
)

MODEL_PATH = Path("models/xg_lgbm.joblib")
FIGURES_DIR = Path("figures")


def eval_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float | str]:
    y_prob_clipped = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return {
        "model": name,
        "log_loss": log_loss(y_true, y_prob_clipped),
        "brier_score": brier_score_loss(y_true, y_prob_clipped),
        "roc_auc": roc_auc_score(y_true, y_prob_clipped),
        "xg_sum_ratio": float(y_prob_clipped.sum() / max(y_true.sum(), 1)),
    }


def build_lgbm_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES + BOOL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ] #przepuszczanie cech numerycznych, cechy kategoryczne przez one hot encoding
    )
    model = LGBMClassifier(
        objective="binary", #klasyfikacja binarna
        n_estimators=400, #liczba drzew
        learning_rate=0.05, #wielkosc kroku, przez ktory mnozony jest gradient
        num_leaves=31, #maks. liczba lisci w drzewei
        min_child_samples=50, #min. liczba danych w jednym lisciu
        subsample_for_bin=50000, #ile danych laduje w jednym binie
        colsample_bytree=0.8, #ile wierszy widzi jedno drzewo
        subsample=0.8, #ile danych losowane do budowy kadzego kolejnego drzewa
        subsample_freq=1, #co ile losowanie danych
        reg_alpha=1.0, #do regularyzacji L1
        reg_lambda=5.0, #do regularyzacji L2
        random_state=42, #ziarno
        n_jobs=-1, #ile rdzeni procesora
        verbose=-1, #wyciszanie ostrzezen
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] Wczytywanie i przygotowanie danych...")
    df = load_and_prepare_shots()
    print(f"[INFO] Strzały po filtrowaniu: {len(df):,} | Gole: {df[TARGET_COL].sum():,} ({df[TARGET_COL].mean():.3%})")

    # Podział grupowy po match_id (80/20)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df[TARGET_COL], groups=df[GROUP_COL]))

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    print(f"[INFO] Train: {len(train_df):,} strzałów | Test: {len(test_df):,} strzałów (rozłączne match_id)")

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    results = []

    # 1. Naiwny baseline (średnia z train)
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    p_dummy = dummy.predict_proba(X_test)[:, 1]
    results.append(eval_metrics("1. Dummy (mean)", y_test, p_dummy))

    # 2. Prosta Regresja Logistyczna (distance + angle)
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    logreg.fit(train_df[["distance", "angle"]], y_train)
    p_logreg = logreg.predict_proba(test_df[["distance", "angle"]])[:, 1]
    results.append(eval_metrics("2. LogReg (dist+angle)", y_test, p_logreg))

    # 3. Główny model: LightGBM Pipeline z monotone_constraints
    print("[INFO] Trenowanie LightGBM Pipeline...")
    lgbm_pipe = build_lgbm_pipeline()

    # Najpierw dopasowujemy sam preprocessor, żeby poznać dokładną liczbę kolumn po OneHotEncoder
    preprocessor = lgbm_pipe.named_steps["preprocessor"]
    X_train_t = preprocessor.fit_transform(X_train)
    feature_names = list(preprocessor.get_feature_names_out())

    # Budujemy monotone_constraints dokładnie pod wygenerowane kolumny
    monotone_constraints = [0] * len(feature_names)
    for idx, name in enumerate(feature_names):
        if name == "num__distance":
            monotone_constraints[idx] = -1  # większy dystans -> niższe lub równe xG
        elif name == "num__angle":
            monotone_constraints[idx] = 1   # większy kąt -> wyższe lub równe xG
        elif name == "num__under_pressure":
            monotone_constraints[idx] = -1

    lgbm_pipe.named_steps["model"].set_params(monotone_constraints=monotone_constraints)
    lgbm_pipe.named_steps["model"].fit(X_train_t, y_train)

    p_lgbm = lgbm_pipe.predict_proba(X_test)[:, 1]
    results.append(eval_metrics("3. LightGBM (full)", y_test, p_lgbm))

    # 4. Benchmark branżowy: xg_statsbomb
    if BENCHMARK_COL in test_df.columns:
        valid_sb = test_df[BENCHMARK_COL].notna().to_numpy()
        p_sb = test_df.loc[valid_sb, BENCHMARK_COL].to_numpy()
        results.append(eval_metrics("4. xg_statsbomb", y_test[valid_sb], p_sb))

    # Tabela wyników
    results_df = pd.DataFrame(results)
    print("\n=== BENCHMARK NA ZBIORZE TESTOWYM (match_id split) ===")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Wykres kalibracji
    fig, ax = plt.subplots(figsize=(7, 6))
    CalibrationDisplay.from_predictions(y_test, p_logreg, n_bins=10, name="LogReg (dist+angle)", ax=ax)
    CalibrationDisplay.from_predictions(y_test, p_lgbm, n_bins=10, name="LightGBM (full)", ax=ax)
    if BENCHMARK_COL in test_df.columns:
        valid_sb = test_df[BENCHMARK_COL].notna().to_numpy()
        CalibrationDisplay.from_predictions(
            y_test[valid_sb],
            test_df.loc[valid_sb, BENCHMARK_COL].to_numpy(),
            n_bins=10,
            name="xg_statsbomb",
            ax=ax,
        )
    ax.set_title("Calibration Curve (Reliability Diagram) — zbiór testowy")
    plt.tight_layout()
    cal_path = FIGURES_DIR / "calibration_curve.png"
    plt.savefig(cal_path, dpi=150)
    print(f"\n[OK] Zapisano wykres kalibracji -> {cal_path}")

    # Zapis gotowego pipeline'u
    joblib.dump(lgbm_pipe, MODEL_PATH)
    print(f"[OK] Zapisano model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()