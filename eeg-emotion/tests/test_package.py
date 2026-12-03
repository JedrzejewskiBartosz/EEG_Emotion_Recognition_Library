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



