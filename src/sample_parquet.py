from pathlib import Path
import json
import polars as pl

EVENTS_DIR = Path("D:/statsbomb_raw/events")
OUT_PATH = Path("data/processed/sample_shots.parquet")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Spłaszcza zagnieżdżone słowniki (np. shot.outcome.name), żeby Parquet był czytelny."""
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            # Listy (np. location, freeze_frame) zamieniamy na string, żeby nie było błędów typów
            items[new_key] = json.dumps(v) if isinstance(v, list) else v
    return items


# tu biore pierwszy plik jaki mam
sample_file = EVENTS_DIR / "7430.json"
print(f"[INFO] Analizuję plik: {sample_file.name}")

events = json.loads(sample_file.read_text(encoding="utf-8"))
shots = [flatten_dict(ev) for ev in events if ev.get("type", {}).get("name") == "Shot"]

print(f"[INFO] Znaleziono {len(shots)} strzałów w tym meczu.")

df = pl.DataFrame(events, infer_schema_length=None)
df.write_parquet(OUT_PATH)

print(f"[OK] Zapisano -> {OUT_PATH} ({len(df.columns)} kolumn)\n")
print("=== LISTA WSZYSTKICH KOLUMN ===")
for col in sorted(df.columns):
    print(f" - {col}")