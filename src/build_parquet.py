from pathlib import Path
import json
import polars as pl

EVENTS_DIR = Path("D:/statsbomb_raw/events")
OUT_PATH = Path("data/processed/statsbomb_shots.parquet")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

rows = []
files = sorted(EVENTS_DIR.glob("*.json"))
print(f"[INFO] Znaleziono {len(files)} plików JSON w {EVENTS_DIR}")

for i, path in enumerate(files, start=1):
    match_id = int(path.stem)
    events = json.loads(path.read_text(encoding="utf-8"))
    for ev in events:
        if ev.get("type", {}).get("name") == "Shot":
            shot = ev.get("shot", {})
            loc = ev.get("location") or [None, None]
            rows.append({
                "match_id": match_id,
                "period": ev.get("period"),
                "minute": ev.get("minute"),
                "team": ev.get("team", {}).get("name"),
                "player": ev.get("player", {}).get("name"),
                "x": loc[0] if len(loc) > 0 else None,
                "y": loc[1] if len(loc) > 1 else None,
                "xg_statsbomb": shot.get("statsbomb_xg"),
                "outcome": shot.get("outcome", {}).get("name"),
                "is_goal": shot.get("outcome", {}).get("name") == "Goal",
                "shot_type": shot.get("type", {}).get("name"),
                "body_part": shot.get("body_part", {}).get("name"),
                "technique": shot.get("technique", {}).get("name"),
                "play_pattern": ev.get("play_pattern", {}).get("name"),
                "under_pressure": bool(ev.get("under_pressure", False)),
                "one_on_one": bool(shot.get("one_on_one", False)),
                "open_goal": bool(shot.get("open_goal", False)),
                "first_time": bool(shot.get("first_time", False)),
            })
    if i % 500 == 0 or i == len(files):
        print(f"[PROGRESS] Przetworzono {i}/{len(files)} meczów (strzałów: {len(rows)})")

df = pl.DataFrame(rows)
df.write_parquet(OUT_PATH)
print(f"[OK] Zapisano {len(df)} wierszy, {len(df.columns)} kolumn -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024 / 1024:.2f} MB)")