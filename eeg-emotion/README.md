# EEG Emotion Recognition Library

Modularna biblioteka Pythona do rozpoznawania stanów emocjonalnych z sygnałów EEG
(preprocessing, ekstrakcja cech, modele ML, ewaluacja i porównania z literaturą).

> **Status:** wczesny etap rozwoju (v0.1.0.dev0). Nazwa pakietu `eeg_emotion` jest tymczasowa.

> EEG nie mierzy bezpośrednio emocji - przewidywania modeli są estymacjami statystycznymi,
> a nie pewnym opisem przeżyć danej osoby.

## Wymagania

- Python 3.11+

## Instalacja (tryb deweloperski)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # rdzeń + narzędzia developerskie
pip install -e ".[dev,torch]"      # + modele neuronowe
pip install -e ".[dev,all]"        # + wszystko (torch, falki, tensory, Riemann)
pre-commit install
```

## Struktura repozytorium

```
src/eeg_emotion/
    data/           # EEGRecording, adaptery datasetów, metadane
    preprocessing/  # filtry, artefakty, segmentacja
    features/       # PSD, DE, falki, tensory, kowariancja
    models/         # klasyczne, neuronowe, multitask
    training/       # trenery, optymalizacja
    evaluation/     # splity, metryki, testy statystyczne, benchmarki
    experiments/    # konfiguracje, śledzenie, raporty
    pipeline/       # inferencja, serializacja
tests/              # testy pytest
examples/           # przykładowe skrypty
docs/               # dokumentacja
```

## Codzienna praca

```bash
ruff check .            # lint
ruff format .           # formatowanie
mypy                    # typy (opcjonalnie)
pytest                  # testy
pytest -m "not slow"    # bez testów wolnych
```

Zasady współpracy i konwencje kodu: zobacz [CONTRIBUTING.md](CONTRIBUTING.md).

## Datasety

Biblioteka **nie zawiera** nagrań EEG. Datasety (DEAP, SEED, SEED-IV, FACED, ...) należy
pobrać samodzielnie, z poszanowaniem ich licencji i warunków dostępu.
