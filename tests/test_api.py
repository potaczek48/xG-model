from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _base_shot(**overrides) -> dict:
    payload = {
        "x": 108.0,
        "y": 40.0,
        "shot_type": "Open Play",
        "body_part": "Right Foot",
        "technique": "Normal",
        "play_pattern": "Regular Play",
        "under_pressure": False,
        "one_on_one": False,
        "open_goal": False,
        "first_time": False,
    }
    payload.update(overrides)
    return payload


def test_health_ok(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_penalty_xg_range(client: TestClient) -> None:
    res = client.post(
        "/predict",
        json=_base_shot(x=108.0, y=40.0, shot_type="Penalty", play_pattern="Other"),
    )
    assert res.status_code == 200
    data = res.json()
    assert 0.70 <= data["xg"] <= 0.90
    assert data["distance"] == pytest.approx(12.0, abs=0.01)
    assert len(data["top_factors"]) > 0


def test_left_right_symmetry(client: TestClient) -> None:
    res_left = client.post("/predict", json=_base_shot(x=105.0, y=30.0))
    res_right = client.post("/predict", json=_base_shot(x=105.0, y=50.0))
    assert res_left.status_code == 200
    assert res_right.status_code == 200

    left = res_left.json()
    right = res_right.json()
    assert left["distance"] == pytest.approx(right["distance"], abs=1e-4)
    assert left["angle_deg"] == pytest.approx(right["angle_deg"], abs=1e-4)
    assert left["xg"] == pytest.approx(right["xg"], abs=1e-4)


def test_goal_line_and_corner_edge_cases(client: TestClient) -> None:
    # Sam środek linii bramkowej (brak dzielenia przez 0 / NaN)
    res_line = client.post("/predict", json=_base_shot(x=120.0, y=40.0))
    assert res_line.status_code == 200
    assert 0.0 <= res_line.json()["xg"] <= 1.0

    # Narożnik boiska — po usunięciu x, y z modelu xG powinno być bardzo niskie
    res_corner = client.post("/predict", json=_base_shot(x=120.0, y=80.0))
    assert res_corner.status_code == 200
    assert res_corner.json()["xg"] < 0.05


def test_under_pressure_monotone_constraint(client: TestClient) -> None:
    res_free = client.post("/predict", json=_base_shot(x=107.28, y=48.74, under_pressure=False))
    res_press = client.post("/predict", json=_base_shot(x=107.28, y=48.74, under_pressure=True))
    assert res_free.status_code == 200
    assert res_press.status_code == 200
    # Dzięki monotone_constraints = -1 presja nigdy nie powinna podnosić xG
    assert res_press.json()["xg"] <= res_free.json()["xg"] + 1e-6


def test_validation_out_of_bounds_returns_422(client: TestClient) -> None:
    res = client.post("/predict", json=_base_shot(x=150.0))
    assert res.status_code == 422


def test_predict_text_too_short_returns_422(client: TestClient) -> None:
    res = client.post("/predict-text", json={"description": "gol"})
    assert res.status_code == 422