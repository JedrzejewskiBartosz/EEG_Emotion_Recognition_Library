"""Wspólne fixtures dla testów."""

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Generator losowy ze stałym seedem (testy muszą być powtarzalne)."""
    return np.random.default_rng(42)


@pytest.fixture
def synthetic_eeg(rng: np.random.Generator) -> np.ndarray:
    """Syntetyczny sygnał EEG o kształcie (n_channels, n_samples)."""
    return rng.standard_normal((32, 128 * 10))
