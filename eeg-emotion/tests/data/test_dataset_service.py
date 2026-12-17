"""Testy jednostkowe dla DatasetImportService (wykrywanie lokalnych danych i integracja)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from eeg_emotion.data import DatasetImportService, UnificationConfig
from eeg_emotion.experiments.configurations.schema import DatasetConfig


def _create_dummy_deap_file(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    with (directory / "s01.dat").open("wb") as fh:
        pickle.dump(
            {
                "data": rng.standard_normal((2, 40, 128 * 5)).astype(np.float32),
                "labels": np.zeros((2, 4), dtype=np.float32),
            },
            fh,
        )


def test_service_detects_existing_direct_dataset_and_skips_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_dummy_deap_file(tmp_path / "DEAP")
    service = DatasetImportService(datasets_dir=tmp_path)

    def _fail_if_called(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("Pobieranie nie powinno zostać wywołane dla istniejącego zbioru!")

    monkeypatch.setattr(service, "_download_kaggle", _fail_if_called)

    assert service.is_downloaded("deap") is True
    path = service.ensure_dataset("deap")
    assert path == (tmp_path / "DEAP").resolve()

    cfg = UnificationConfig(target_sfreq=128.0, target_channels=14, window_samples=256)
    data = service.load("deap", config=cfg)
    assert data.shape == (2, 14, 256)
    assert data.dtype == np.float32


def test_service_detects_existing_kagglehub_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kaggle_dir = (
        tmp_path / "kagglehub" / "datasets" / "manh123df" / "deap-dataset" / "versions" / "1"
    )
    _create_dummy_deap_file(kaggle_dir)

    service = DatasetImportService(datasets_dir=tmp_path)
    monkeypatch.setattr(
        service,
        "_download_kaggle",
        lambda *_a, **_kw: pytest.fail("Nie powinno pobierać istniejącego cache kagglehub"),
    )

    assert service.is_downloaded("deap") is True
    assert service.find_local_path("deap") is not None


def test_service_raises_when_missing_and_auto_download_disabled(tmp_path: Path) -> None:
    service = DatasetImportService(datasets_dir=tmp_path)
    assert service.is_downloaded("deap") is False

    with pytest.raises(FileNotFoundError, match="nie został znaleziony"):
        service.load("deap", auto_download=False)


def test_service_loads_from_experiment_dataset_config(tmp_path: Path) -> None:
    custom_dir = tmp_path / "my_deap"
    _create_dummy_deap_file(custom_dir)

    dataset_cfg = DatasetConfig(name="deap", parameters={"data_path": str(custom_dir)})
    unify_cfg = UnificationConfig(target_sfreq=128.0, target_channels=14, window_samples=256)

    service = DatasetImportService(datasets_dir=tmp_path / "empty_cache")
    data = service.load_from_config(dataset_cfg, unification=unify_cfg, auto_download=False)
    assert data.shape == (2, 14, 256)
    assert data.dtype == np.float32
