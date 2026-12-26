from __future__ import annotations

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.api.schemas import ShotFeatures

load_dotenv()

SYSTEM_INSTRUCTION = """
Jesteś ekspertem od danych piłkarskich StatsBomb (boisko 120 x 80 jardów, bramka rywala znajduje się w punkcie x=120, y=40).
Twoim zadaniem jest przekształcenie opisu strzału w ustrukturyzowane cechy zgodne ze schematem ShotFeatures.
Wskazówki przestrzenne:
- Linia bramkowa: x = 120
- Punkt karny (11 m / 12 jardów): x = 108, y = 40
- Linia pola karnego (16.5 m / 18 jardów): x = 102
- Pole bramkowe (5.5 m / 6 jardów): x = 114
- Szerokość pola karnego: y od 18 do 62 (środek to y = 40).
- Jeśli to rzut karny (Penalty), ustaw x=108, y=40, shot_type="Penalty", play_pattern="Other".
- Jeśli brakuje jakiejś informacji w opisie (np. minuty), użyj rozsądnej wartości domyślnej.
"""


def parse_shot_description(description: str) -> ShotFeatures:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Brak zmiennej środowiskowej GEMINI_API_KEY w pliku .env")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=description,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=ShotFeatures, #tutaj wymuszam format odpowiedzi
            temperature=0.0,
        ),
    )
    return ShotFeatures.model_validate_json(response.text)