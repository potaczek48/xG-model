import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

RAW_DIR = Path("D:/statsbomb_raw")
MATCHES_DIR = RAW_DIR / "matches"
EVENTS_DIR = RAW_DIR / "events"

MAX_WORKERS = 12


def download_file(url: str, target: Path, session: requests.Session | None = None) -> bool:
    """Pobiera plik z URL do target. Zwraca True, jeśli pobrano nowy plik, False jeśli pominięto lub błąd."""
    if target.exists():
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    getter = session.get if session else requests.get
    try:
        resp = getter(url, timeout=30)
        resp.raise_for_status()
        target.write_bytes(resp.content)
        return True
    except requests.RequestException as e:
        print(f"[ERR] {url} -> {e}")
        return False


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MATCHES_DIR.mkdir(parents=True, exist_ok=True)
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pobierz listę wszystkich rozgrywek i sezonów
    comps_path = RAW_DIR / "competitions.json"
    if not comps_path.exists():
        print("[GET] Pobieranie competitions.json...")
        download_file(f"{BASE_URL}/competitions.json", comps_path)
    else:
        print("[SKIP] competitions.json już istnieje.")

    competitions = json.loads(comps_path.read_text(encoding="utf-8"))
    print(f"[INFO] Znaleziono {len(competitions)} kombinacji liga/sezon.")

    # 2. Pobierz listy meczów dla każdej ligi i sezonu
    match_ids: set[int] = set()
    with requests.Session() as session:
        for comp in competitions:
            comp_id = comp["competition_id"]
            season_id = comp["season_id"]
            url = f"{BASE_URL}/matches/{comp_id}/{season_id}.json"
            target = MATCHES_DIR / f"{comp_id}_{season_id}.json"

            if download_file(url, target, session):
                print(f"[OK] Mecze: {comp['competition_name']} ({comp['season_name']})")

            if target.exists():
                matches = json.loads(target.read_text(encoding="utf-8"))
                for m in matches:
                    match_ids.add(m["match_id"])

    print(f"[INFO] Łącznie unikalnych meczów do pobrania: {len(match_ids)}")

    # 3. Pobierz eventy dla wszystkich meczów (równolegle)
    to_download = [
        (f"{BASE_URL}/events/{mid}.json", EVENTS_DIR / f"{mid}.json")
        for mid in sorted(match_ids)
        if not (EVENTS_DIR / f"{mid}.json").exists()
    ]

    if not to_download:
        print("[SKIP] Wszystkie pliki z eventami są już pobrane.")
        return

    print(f"[GET] Pobieranie {len(to_download)} brakujących plików z eventami (wątki: {MAX_WORKERS})...")
    downloaded = 0
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(download_file, url, target, session): target.name
                for url, target in to_download
            }
            for i, future in enumerate(as_completed(futures), start=1):
                if future.result():
                    downloaded += 1
                if i % 100 == 0 or i == len(to_download):
                    print(f"[PROGRESS] {i}/{len(to_download)} (nowe: {downloaded})")

    print(f"[DONE] Zakończono. Pobrano {downloaded} nowych plików z eventami do {EVENTS_DIR}.")


if __name__ == "__main__":
    main()