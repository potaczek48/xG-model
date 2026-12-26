from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ShotFeatures(BaseModel):
    x: float = Field(..., ge=0.0, le=120.0, description="Współrzędna X na boisku StatsBomb (0-120, bramka rywala jest na 120).")
    y: float = Field(..., ge=0.0, le=80.0, description="Współrzędna Y na boisku StatsBomb (0-80, środek bramki jest na 40).")
    minute: int = Field(default=45, ge=0, le=130, description="Minuta meczu.")
    under_pressure: bool = Field(default=False, description="Czy strzał był oddany pod presją obrońcy.")
    one_on_one: bool = Field(default=False, description="Czy była to sytuacja sam na sam z bramkarzem.")
    open_goal: bool = Field(default=False, description="Czy bramka była pusta (np. po minięciu bramkarza).")
    first_time: bool = Field(default=False, description="Czy strzał był oddany z pierwszej piłki (bez przyjęcia).")
    shot_type: Literal["Open Play", "Free Kick", "Penalty"] = Field(default="Open Play")
    body_part: Literal["Right Foot", "Left Foot", "Head", "Other"] = Field(default="Right Foot")
    technique: Literal[
        "Normal", "Half Volley", "Volley", "Overhead Kick", "Diving Header", "Lob", "Backheel"
    ] = Field(default="Normal")
    play_pattern: Literal[
        "Regular Play", "From Corner", "From Free Kick", "From Throw In",
        "From Counter", "From Goal Kick", "From Keeper", "From Kick Off", "Other"
    ] = Field(default="Regular Play")


class ShotTextRequest(BaseModel):
    description: str = Field(
        ...,
        min_length=5,
        examples=["Napastnik sam na sam z 11. metra na wprost bramki, uderzenie lewą nogą z pierwszej piłki pod presją."],
    )


class XGResponse(BaseModel):
    xg: float = Field(..., description="Przewidywane prawdopodobieństwo gola (0.0 - 1.0).")
    distance: float = Field(..., description="Wyliczony dystans do środka bramki (120, 40) w jardach.")
    angle_deg: float = Field(..., description="Wyliczony kąt widzenia bramki w stopniach.")
    top_factors: list[str] = Field(
        default_factory=list,
        description="Najważniejsze czynniki wpływające na predykcję (SHAP w skali log-odds).")
    parsed_features: ShotFeatures