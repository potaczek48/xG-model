from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

FOOT_ONLY_TECHNIQUES = {"Volley", "Half Volley", "Overhead Kick", "Backheel"}


class ShapFactor(BaseModel):
    name: str
    val: float


class ShotFeatures(BaseModel):
    x: float = Field(..., ge=0.0, le=120.0, description="Współrzędna X na boisku StatsBomb (0-120, bramka rywala jest na 120).")
    y: float = Field(..., ge=0.0, le=80.0, description="Współrzędna Y na boisku StatsBomb (0-80, środek bramki jest na 40).")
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

    @model_validator(mode="after")
    def validate_football_rules(self) -> "ShotFeatures":
        in_penalty_box = (102.0 <= self.x <= 120.0) and (18.0 <= self.y <= 62.0)

        if self.shot_type == "Free Kick" and in_penalty_box:
            self.shot_type = "Penalty"

        if self.shot_type == "Penalty":
            self.x = 108.0
            self.y = 40.0
            self.play_pattern = "Other"
            self.under_pressure = False
            self.one_on_one = False
            self.open_goal = False
            self.first_time = False
            self.technique = "Normal"
            if self.body_part == "Head":
                self.body_part = "Right Foot"

        if self.open_goal and self.one_on_one:
            self.one_on_one = False

        if self.body_part == "Head" and self.technique in FOOT_ONLY_TECHNIQUES:
            self.technique = "Normal"

        return self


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
    top_factors: list[ShapFactor]
    parsed_features: ShotFeatures