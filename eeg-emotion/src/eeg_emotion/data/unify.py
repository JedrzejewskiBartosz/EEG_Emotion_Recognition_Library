"""Ujednolicenie sygnałów EEG do stałego formatu (C, T) oraz (N, C, T) w float32."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

Float32Array = NDArray[np.float32]
WindowMode = Literal["crop", "slice"]


@dataclass(frozen=True)
class UnificationConfig:
    """Parametry docelowego, ujednoliconego formatu sygnału EEG.

    Attributes:
        target_sfreq: Docelowa częstotliwość próbkowania w Hz (np. 128.0 lub 200.0).
        target_channels: Docelowa liczba kanałów ``C`` (np. 14, 32 lub 62).
        window_samples: Docelowa liczba próbek czasowych ``T`` w pojedynczym oknie.
        window_mode: Sposób obsługi zbyt długich sygnałów:
            - ``"crop"``: przycięcie do pierwszych ``T`` próbek -> zwraca ``(C, T)``,
            - ``"slice"``: pocięcie na kolejne okna długości ``T`` -> zwraca ``(K, C, T)``.
        step_samples: Krok okna w trybie ``"slice"`` (domyślnie ``window_samples``).
        normalize: Czy zastosować normalizację per kanał ``(x - mean) / (std + eps)``.
        channel_indices: Opcjonalna lista indeksów kanałów do wyboru, gdy kanałów jest za dużo.
        eps: Mała stała stabilizująca dzielenie w normalizacji (domyślnie ``1e-6``).
    """

    target_sfreq: float = 128.0
    target_channels: int = 14
    window_samples: int = 1280
    window_mode: WindowMode = "crop"
    step_samples: int | None = None
    normalize: bool = True
    channel_indices: Sequence[int] | None = None
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.target_sfreq <= 0:
            raise ValueError(f"target_sfreq musi być dodatnie, otrzymano {self.target_sfreq}.")
        if self.target_channels <= 0:
            raise ValueError(
                f"target_channels musi być dodatnie, otrzymano {self.target_channels}."
            )
        if self.window_samples <= 0:
            raise ValueError(f"window_samples musi być dodatnie, otrzymano {self.window_samples}.")
        if self.window_mode not in ("crop", "slice"):
            raise ValueError(f"Nieznany tryb window_mode: {self.window_mode!r}.")
        if self.step_samples is not None and self.step_samples <= 0:
            raise ValueError(f"step_samples musi być dodatnie, otrzymano {self.step_samples}.")
        if self.channel_indices is not None and len(self.channel_indices) > self.target_channels:
            raise ValueError(
                f"Liczba channel_indices ({len(self.channel_indices)}) przekracza "
                f"target_channels ({self.target_channels})."
            )


def _validate_2d(signal: np.ndarray) -> Float32Array:
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"Sygnał EEG musi mieć kształt 2D (kanały, próbki), otrzymano {arr.shape}."
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Sygnał EEG nie może być pusty, otrzymano kształt {arr.shape}.")
    return arr


def resample_eeg(
    signal: np.ndarray,
    source_sfreq: float,
    target_sfreq: float,
) -> Float32Array:
    """Przepróbkowuje sygnał ``(C, T)`` z ``source_sfreq`` na ``target_sfreq``."""
    arr = _validate_2d(signal)
    if source_sfreq <= 0 or target_sfreq <= 0:
        raise ValueError("Częstotliwości próbkowania muszą być dodatnie.")
    if np.isclose(source_sfreq, target_sfreq):
        return arr

    ratio = Fraction(target_sfreq / source_sfreq).limit_denominator(1000)
    resampled = resample_poly(arr, up=ratio.numerator, down=ratio.denominator, axis=1)
    return np.asarray(resampled, dtype=np.float32)


def align_channels(
    signal: np.ndarray,
    target_channels: int,
    channel_indices: Sequence[int] | None = None,
) -> Float32Array:
    """Dopasowuje liczbę kanałów do ``target_channels`` (wybór/przycięcie lub padding zerami)."""
    arr = _validate_2d(signal)
    n_channels = arr.shape[0]

    if channel_indices is not None:
        arr = arr[list(channel_indices), :]
        n_channels = arr.shape[0]

    if n_channels > target_channels:
        return np.asarray(arr[:target_channels, :], dtype=np.float32)
    if n_channels < target_channels:
        pad_width = target_channels - n_channels
        padded = np.pad(arr, ((0, pad_width), (0, 0)), mode="constant", constant_values=0.0)
        return np.asarray(padded, dtype=np.float32)
    return arr


def fit_window(
    signal: np.ndarray,
    window_samples: int,
    mode: WindowMode = "crop",
    step_samples: int | None = None,
) -> Float32Array:
    """Dopasowuje oś czasu do ``window_samples``.

    - Dla ``mode="crop"`` zwraca ``(C, T)`` (przycięcie lub dopełnienie zerami na końcu).
    - Dla ``mode="slice"`` zwraca ``(K, C, T)`` (kolejne okna długości ``T``;
      jeśli sygnał jest krótszy niż ``T``, zwraca jedno okno ``(1, C, T)`` dopełnione zerami).
    """
    arr = _validate_2d(signal)
    n_samples = arr.shape[1]

    if n_samples < window_samples:
        padded = np.pad(
            arr,
            ((0, 0), (0, window_samples - n_samples)),
            mode="constant",
            constant_values=0.0,
        )
        padded_f32 = np.asarray(padded, dtype=np.float32)
        return padded_f32 if mode == "crop" else padded_f32[np.newaxis, :, :]

    if mode == "crop":
        return np.asarray(arr[:, :window_samples], dtype=np.float32)

    step = step_samples if step_samples is not None else window_samples
    starts = range(0, n_samples - window_samples + 1, step)
    windows = [arr[:, start : start + window_samples] for start in starts]
    return np.stack(windows, axis=0).astype(np.float32, copy=False)


def normalize_per_channel(signal: np.ndarray, eps: float = 1e-6) -> Float32Array:
    """Normalizuje każdy kanał osobno w osi czasu: ``(x - mean) / (std + eps)``."""
    arr = _validate_2d(signal)
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    normalized = (arr - mean) / (std + np.float32(eps))
    return np.asarray(normalized, dtype=np.float32)


def unify_signal(
    signal: np.ndarray,
    source_sfreq: float,
    config: UnificationConfig | None = None,
) -> Float32Array:
    """Przeprowadza pojedynczy sygnał ``(C_src, T_src)`` przez pełną unifikację.

    Kolejność operacji:
    1. Resampling do ``config.target_sfreq`` (jeśli inne niż ``source_sfreq``).
    2. Dopasowanie liczby kanałów do ``config.target_channels``.
    3. Dopasowanie długości okna do ``config.window_samples`` (``crop`` lub ``slice``).
    4. Normalizacja per kanał ``(x - mean) / (std + 1e-6)`` (jeśli ``config.normalize``).

    Zwraca:
        - ``(C, T)`` typu ``float32`` dla ``window_mode="crop"``,
        - ``(K, C, T)`` typu ``float32`` dla ``window_mode="slice"``.
    """
    cfg = config or UnificationConfig()
    out = resample_eeg(signal, source_sfreq=source_sfreq, target_sfreq=cfg.target_sfreq)
    out = align_channels(
        out,
        target_channels=cfg.target_channels,
        channel_indices=cfg.channel_indices,
    )
    windowed = fit_window(
        out,
        window_samples=cfg.window_samples,
        mode=cfg.window_mode,
        step_samples=cfg.step_samples,
    )

    if not cfg.normalize:
        return np.asarray(windowed, dtype=np.float32)

    if windowed.ndim == 2:
        return normalize_per_channel(windowed, eps=cfg.eps)

    normalized_windows = [normalize_per_channel(w, eps=cfg.eps) for w in windowed]
    return np.stack(normalized_windows, axis=0).astype(np.float32, copy=False)


def unify_signals(
    signals: Iterable[np.ndarray],
    source_sfreq: float,
    config: UnificationConfig | None = None,
) -> Float32Array:
    """Ujednolica kolekcję sygnałów ``(C_src, T_src)`` do tablicy ``(N, C, T)`` ``float32``."""
    cfg = config or UnificationConfig()
    chunks: list[Float32Array] = []

    for sig in signals:
        unified = unify_signal(sig, source_sfreq=source_sfreq, config=cfg)
        if unified.ndim == 2:
            chunks.append(unified[np.newaxis, :, :])
        else:
            chunks.append(unified)

    if not chunks:
        return np.empty((0, cfg.target_channels, cfg.window_samples), dtype=np.float32)

    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
