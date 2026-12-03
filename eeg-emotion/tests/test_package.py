"""Podstawowe testy instalacji pakietu."""

import importlib

import pytest

from src import eeg_emotion

SUBPACKAGES = [
    "data",
    "preprocessing",
    "features",
    "models",
    "training",
    "evaluation",
    "experiments",
    "pipeline",
]


def test_package_exposes_version() -> None:
    assert isinstance(eeg_emotion.__version__, str)
    assert eeg_emotion.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_is_importable(name: str) -> None:
    module = importlib.import_module(f"eeg_emotion.{name}")
    assert module.__doc__


def test_synthetic_eeg_fixture_shape(synthetic_eeg) -> None:
    assert synthetic_eeg.shape == (32, 1280)
