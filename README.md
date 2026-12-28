# Explainable xG model

Model xG na podstawie StatsBomb Open Data z wyjaśnialnością SHAP, z wykorzystaniem FastAPI, parserem LLM, UI/UX.

## 1. Wyniki i benchmark
| Model | Log Loss ↓ | Brier Score ↓ | ROC-AUC ↑ | xG Sum Ratio |
| :--- | :---: | :---: | :---: | :---: |
| Dummy (mean) | 0.3418 | 0.0961 | 0.5000 | 1.0234 |
| LogReg (dist + angle) | 0.3016 | 0.0871 | 0.7507 | 1.0236 |
| **LightGBM (full, v3)** | **0.2698** | **0.0770** | **0.8079** | **1.0208** |
| StatsBomb xG (benchmark) | 0.2635 | 0.0751 | 0.8220 | 0.9580 |

Celem porównania wyników modelu zestawiono je z modelem naiwnym przypisującym sztywną wartość 0.1 dla każdego zdarzenia (wartość będąca odsetkiem goli do wszystkich strzałów), prostą regresją logistyczną bazującą jedynie na dystansie i kącie strzału oraz benchmarkiem z StatsBomb Open Data.

Wyniki są zadowalające, widoczna jest znaczna poprawa między modelami w każdej metryce.

## 2. Wyjaśnialność i diagnostyka modelu

Dokładna kalibracja modelu w zestawieniu z pozostałymi prezentuje się następująco.
![Krzywa kalibracji modelu LightGBM](figures/calibration_curve.png)
Widać delikatne odchylenia od prostej y=x w przedziałach 0.4-0.6 oraz 0.6-0.8, których pochodzenie zostało wyjaśnione w folderze [`notebooks`](notebooks/02_model_evaluation.ipynb).

Wyjaśnialność przewidywań przedstawiono na wykresie SHAP.
![Wyjaśnialność modelu](figures/shap_summary.png)
Bez niespodzianek, największy wpływ na xG ma dystans oraz kąt. Zwraca uwagę duży spadek szansy na bramkę przy strzale z główki oraz duży wzrost przy strzale lobem - bardziej rozbudowana analiza znajduje się w folderze [`notebooks`](notebooks).

Podstawowym problemem modelu jest bazowanie na dwóch cechach przestrzennych oraz kilku kategorycznych - w szerszej perspektywie daje to mało informacji. Nie wiadomo, czy w danej sytuacji zawodnik miał zasłoniętą bramkę, czy bramkarz był odpowiednio ustawiony, gdzie na boisku znajdowali się pozostali zawodnicy z drużyny. Te informacje mogą zostać wyciągnięte z  kolumny *freezeframe* w dalszej części rozwoju projektu. Z tego powodu predykcje modelu są odbiegające od benchmarku. 

Chcąc usprawnić dokładność modelu i zwiększyć jego wiedzę domenową, wprowadzono więzy monotoniczności na cechy *distance*, *angle* oraz *under_pressure*. Wymuszają one spadek szansy na gola wraz ze wzrostem dystansu, spadkiem kąta oraz występowaniem presji przeciwnika. Zdecydowano się na taki zabieg ze względu na anomalie przy rzadkich sytuacjach, m.in. strzale spod chorągiewki rzutu rożnego.

## 3. Demo (UI + LLM Parser)
Utworzono interfejs graficzny dla modelu, który wylicza xG dla danych wprowadzonych przez użytkownika.
![Wygląd aplikacji webowej](figures/mockup.png)
Dostępne są dwa tryby:
- wpisanie danych "na sztywno", podając współrzędne strzału i wybierając z listy cechy,
- opis słowny sytuacji konwertowany przez Structured Outputs na JSONa z cechami.

Współrzędne można wpisać dwojako: jako odległość od bramki przeciwnika lub jako współrzędne zgodne z nazewnictwem StatsBomb. Dodatkowo jest opcja ręcznego przesunięcia punktu na makiecie boiska.

## 4. Dane i kluczowe decyzje z EDA
Dane zostały pobrane z [`https://github.com/hudl/open-data`](https://github.com/hudl/open-data). Po sprawdzeniu ich kompletności nie było potrzeby imputacji ani uzupełnienia braków innymi sposobami - zbiór był w pełni kompletny.

Jako preprocessing odfiltrowano strzały z cechą *Kick-off* oraz *Corner*. Wynikało to z ich niewielkiego udziału w całej analizie i potencjalnym zaszumieniu zbioru - strzały po rzutach rożnych miały niekorzystną specyfikę, o czym więcej można przeczytać w [`notebooks`](notebooks/01_eda_shots.ipynb). Odfiltrowano również konkurs rzutów karnych.

## 5. Architektura i struktura projektu
Pipeline danych w projekcie:
`ingest.py` -> `build_parquet.py` -> `ml` -> `api` -> `web`

Struktura repozytorium:
```text
├── src/
│   ├── ingest.py              # Wielowątkowe pobieranie surowych JSON-ów ze StatsBomb Open Data
│   ├── build_parquet.py       # konwersja JSON -> data/processed/statsbomb_shots.parquet
│   ├── ml/
│   │   ├── features.py        # Czyszczenie danych i inżynieria cech
│   │   ├── train.py           # Trening LightGBM, walidacja GroupShuffleSplit
│   │   └── explain.py         # Wyjaśnialność SHAP
│   └── api/
│       ├── main.py            # Serwis FastAPI
│       ├── parser.py          # LLM podpięty do konwertowania na JSON przez Structured Outputs
│       ├── schemas.py         # Schematy i walidacja Pydantic
│       └── web/
│           └── index.html     # UI/UX
├── notebooks/
│   ├── 01_eda_shots.ipynb     # EDA w Polars, braki danych, korelacje i anomalie
│   └── 02_model_evaluation.ipynb  # Kalibracja, diagnostyka błędów
|   └── 03_model_explain.ipynb # Wykres SHAP oraz historia zmian modelu
├── reports/
│   └── figures/               # Wygenerowane wykresy
└── models/
    └── xg_lgbm.joblib         # Zapisany pipeline LightGBM
```

## 6. Jak uruchomić lokalnie

### Wymagania
- Python 3.12+
- Menedżer pakietów [`uv`](https://docs.astral.sh/uv/)
- Klucz API Google Gemini w zmiennej środowiskowej `GEMINI_API_KEY` (wymagany wyłącznie dla endpointu `/predict-text`)

### Instalacja i konfiguracja

### Opcja A: Docker 
```bash
docker build -t xg-estimator .
docker run --rm -p 8000:8000 --env-file .env xg-estimator
```

### Opcja B: lokalnie
```bash
git clone <URL_TWOJEGO_REPO>
cd bitehack-sprint
uv sync
```

Utwórz plik `.env` w głównym katalogu projektu:
```env
GEMINI_API_KEY=twoj_klucz_api
```

W razie chęci przetrenowania modelu na wygenerowanym `data/processed/statsbomb_shots.parquet`:
```bash
uv run python src/ml/train.py
```

### Uruchomienie aplikacji (FastAPI + UI)
```bash
uv run uvicorn src.api.main:app --reload
```
Aplikacja będzie dostępna pod adresem:
- Interfejs webowy (UI): `[http://127.0.0.1:8000/](http://127.0.0.1:8000/)`
- Dokumentacja API (Swagger): `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`

### Testy automatyczne
```bash
uv run pytest -v
```
Testy (`tests/test_api.py`) weryfikują m.in. endpoint `/health`, realizm predykcji dla rzutu karnego, symetrię lewo/prawo, przypadki brzegowe na linii bramkowej, monotoniczność `under_pressure` oraz walidację Pydantic (kody `422`).

## 7. Potencjalne ulepszenia

- Ekstrakcja cech z *freezeframe* celem dopełnienia kontekstu o ustawieniu drużyny oraz obrońców i bramkarza.
- Dodanie kontekstu podania poprzedzającego strzał.
