# Contributing

## Workflow

1. Branch z `main`: `feature/<krótki-opis>`, `fix/<opis>`, `docs/<opis>`.
2. Małe, skupione PR-y powiązane z taskiem (np. `Task 1.1`).
3. Przed pushem: `pre-commit run --all-files` i `pytest`.
4. Przeciągnięcie taska/PR do kolumny **In review** (lub dodanie etykiety `in review`)
   automatycznie przydziela 2 reviewerów (patrz `.github/workflows/assign-reviewers.yml`).
5. Merge wymaga co najmniej 1 approve i zielonego CI.

## Konwencje kodu

- Python 3.11+, długość linii 100, formatowanie i lint: **Ruff** (`ruff format`, `ruff check`).
- Adnotacje typów dla publicznych funkcji i klas; `mypy` jest opcjonalny, ale nowy kod
  powinien przechodzić bez błędów.
- Nazewnictwo: moduły/pakiety `snake_case`, klasy `PascalCase`, stałe `UPPER_SNAKE_CASE`.
- Docstringi w stylu NumPy (parametry, zwracane wartości, kształty tablic, np. `(n_channels, n_samples)`).
- Kod i identyfikatory po angielsku; komentarze i dokumentacja wewnętrzna mogą być po polsku lub angielsku (spójnie w obrębie pliku).
- Zależności opcjonalne (torch, tensorly, ...) importujemy leniwie i zgłaszamy czytelny błąd, gdy ich brakuje.
- Żadnych danych EEG w repozytorium (licencje datasetów). Do testów używamy sygnałów syntetycznych.

## Zasady poprawności naukowej (kluczowe)

- Transformacje uczące się parametrów (skalery, PCA, Tucker) dopasowujemy **tylko na zbiorze treningowym**.
- Okna z tego samego trialu nigdy nie trafiają jednocześnie do train i test.
- Główna ewaluacja: podział niezależny od uczestników (grouped K-fold / LOSO).
- Zachowujemy identyfikatory: dataset, uczestnik, sesja, trial, stimulus oraz oryginalne etykiety.

## Konwencje testów

- Katalog `tests/` odzwierciedla strukturę `src/eeg_emotion/` (`tests/data/test_*.py` itd.).
- Pliki `test_*.py`, funkcje `test_<co>_<warunek>_<oczekiwanie>`.
- Dane: syntetyczne (`numpy.random.default_rng(seed)`), zawsze ze stałym seedem.
- Markery: `slow`, `integration`, `requires_torch`, `requires_data`.
- Wspólne fixtures w `tests/conftest.py`.
- Każda poprawka błędu zawiera test regresyjny.
