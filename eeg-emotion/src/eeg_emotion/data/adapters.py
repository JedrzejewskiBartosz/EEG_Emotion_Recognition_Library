"""Adaptery zbiorów EEG zwracające sygnał (kanały, próbki) oraz zunifikowane (N, C, T)."""

from __future__ import annotations

import pickle
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from eeg_emotion.data.unify import Float32Array, UnificationConfig, unify_signal

_SEED_TRIAL_RE = re.compile(r".*_eeg(\d+)$", re.IGNORECASE)


def _read_mne_eeg(path: Path) -> tuple[Float32Array, float]:
    """Wczytuje plik .edf / .bdf / .fif / .set przez MNE jako (kanały, próbki) float32 + sfreq."""
    import mne

    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    eeg_picks = mne.pick_types(raw.info, eeg=True)
    if len(eeg_picks) > 0:
        raw.pick(eeg_picks)
    data = np.asarray(raw.get_data(), dtype=np.float32)
    sfreq = float(raw.info["sfreq"])
    return data, sfreq


def _ensure_channel_first(arr: np.ndarray, expected_channels: int | None = None) -> Float32Array:
    """Wymusza konwencję 2D (kanały, próbki) float32."""
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 2:
        raise ValueError(f"Oczekiwano tablicy 2D, otrzymano kształt {out.shape}.")
    if expected_channels is not None:
        if out.shape[0] == expected_channels:
            return out
        if out.shape[1] == expected_channels:
            return out.T
    # Heurystyka gdy nie podano liczby kanałów: czas jest dłuższy niż liczba kanałów.
    if out.shape[0] > out.shape[1]:
        return out.T
    return out


class BaseEEGAdapter(ABC):
    """Bazowy adapter: otwiera natywny format zbioru i zwraca sygnały (C, T) + sfreq."""

    dataset_name: str
    default_sfreq: float

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Ścieżka zbioru nie istnieje: {self.root_dir}")

    @abstractmethod
    def iter_raw_signals(
        self,
        max_files: int | None = None,
    ) -> Iterator[tuple[Float32Array, float]]:
        """Zwraca pary ``(signal, source_sfreq)``, gdzie ``signal`` ma kształt ``(C, T)``."""

    def load_unified(
        self,
        config: UnificationConfig | None = None,
        *,
        max_files: int | None = None,
    ) -> Float32Array:
        """Wczytuje zbiór i zwraca zunifikowaną tablicę ``(N, C, T)`` typu ``float32``."""
        cfg = config or UnificationConfig()
        chunks: list[Float32Array] = []

        for signal, sfreq in self.iter_raw_signals(max_files=max_files):
            unified = unify_signal(signal, source_sfreq=sfreq, config=cfg)
            if unified.ndim == 2:
                chunks.append(unified[np.newaxis, :, :])
            else:
                chunks.append(unified)

        if not chunks:
            return np.empty((0, cfg.target_channels, cfg.window_samples), dtype=np.float32)

        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


class DEAPAdapter(BaseEEGAdapter):
    """Adapter dla DEAP (.dat / .mat, 32 kanały EEG, 128 Hz)."""

    dataset_name = "deap"
    default_sfreq = 128.0
    n_eeg_channels = 32
    baseline_samples = 3 * 128

    def __init__(self, root_dir: str | Path, *, strip_baseline: bool = True) -> None:
        super().__init__(root_dir)
        self.strip_baseline = strip_baseline

    def _find_files(self) -> list[Path]:
        dat_files = sorted(self.root_dir.rglob("s[0-9][0-9].dat"))
        if dat_files:
            return dat_files
        mat_files = sorted(self.root_dir.rglob("s[0-9][0-9].mat"))
        if mat_files:
            return mat_files
        raise FileNotFoundError(f"Brak plików DEAP (s01.dat..s32.dat / .mat) w {self.root_dir}")

    def iter_raw_signals(
        self,
        max_files: int | None = None,
    ) -> Iterator[tuple[Float32Array, float]]:
        files = self._find_files()
        if max_files is not None:
            files = files[:max_files]

        for path in files:
            if path.suffix.lower() == ".dat":
                with path.open("rb") as fh:
                    content: dict[str, Any] = pickle.load(fh, encoding="latin1")
                data = np.asarray(content["data"], dtype=np.float32)
            else:
                mat = loadmat(path)
                data = np.asarray(mat["data"], dtype=np.float32)

            # data: (n_trials, 40, 8064) -> pierwsze 32 kanały to EEG
            for trial in data:
                eeg = trial[: self.n_eeg_channels, :]
                if self.strip_baseline and eeg.shape[1] > self.baseline_samples:
                    eeg = eeg[:, self.baseline_samples :]
                yield np.asarray(eeg, dtype=np.float32), self.default_sfreq


class SEEDAdapter(BaseEEGAdapter):
    """Adapter dla SEED (.mat z kluczami *_eeg1..15, 62 kanały EEG, 200 Hz)."""

    dataset_name = "seed"
    default_sfreq = 200.0
    n_eeg_channels = 62

    def _find_files(self) -> list[Path]:
        candidates = [
            p
            for p in sorted(self.root_dir.rglob("*.mat"))
            if p.name.lower() != "label.mat" and not p.name.startswith(".")
        ]
        if not candidates:
            raise FileNotFoundError(f"Brak plików .mat dla SEED w {self.root_dir}")
        return candidates

    def iter_raw_signals(
        self,
        max_files: int | None = None,
    ) -> Iterator[tuple[Float32Array, float]]:
        files = self._find_files()
        if max_files is not None:
            files = files[:max_files]

        for path in files:
            mat = loadmat(path)
            trial_keys: list[tuple[int, str]] = []
            for key in mat:
                match = _SEED_TRIAL_RE.match(key)
                if match:
                    trial_keys.append((int(match.group(1)), key))
            trial_keys.sort(key=lambda item: item[0])

            for _, key in trial_keys:
                eeg = _ensure_channel_first(mat[key], expected_channels=self.n_eeg_channels)
                yield eeg, self.default_sfreq


class SEEDIVAdapter(SEEDAdapter):
    """Adapter dla SEED-IV (.mat w eeg_raw_data/1..3, 62 kanały EEG, 200 Hz)."""

    dataset_name = "seed-iv"
    default_sfreq = 200.0
    n_eeg_channels = 62

    def _find_files(self) -> list[Path]:
        raw_dir = self.root_dir / "eeg_raw_data"
        search_root = raw_dir if raw_dir.is_dir() else self.root_dir
        candidates = [
            p
            for p in sorted(search_root.rglob("*.mat"))
            if p.name.lower() != "label.mat" and not p.name.startswith(".")
        ]
        if not candidates:
            raise FileNotFoundError(f"Brak plików .mat dla SEED-IV w {self.root_dir}")
        return candidates


class DREAMERAdapter(BaseEEGAdapter):
    """Adapter dla DREAMER (DREAMER.mat, 14 kanałów EEG, 128 Hz)."""

    dataset_name = "dreamer"
    default_sfreq = 128.0
    n_eeg_channels = 14

    def _find_mat_file(self) -> Path:
        if self.root_dir.is_file() and self.root_dir.suffix.lower() == ".mat":
            return self.root_dir
        matches = sorted(self.root_dir.rglob("DREAMER.mat"))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Nie znaleziono DREAMER.mat w {self.root_dir}")

    def iter_raw_signals(
        self,
        max_files: int | None = None,
    ) -> Iterator[tuple[Float32Array, float]]:
        mat_path = self._find_mat_file()
        mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        dreamer = mat["DREAMER"]
        sfreq = float(getattr(dreamer, "EEG_SamplingRate", self.default_sfreq))
        subjects = np.atleast_1d(dreamer.Data)
        if max_files is not None:
            subjects = subjects[:max_files]

        for subj in subjects:
            stimuli = np.atleast_1d(subj.EEG.stimuli)
            for trial in stimuli:
                eeg = _ensure_channel_first(trial, expected_channels=self.n_eeg_channels)
                yield eeg, sfreq


class FACEDAdapter(BaseEEGAdapter):
    """Adapter dla FACED (.pkl / .mat / .edf / .bdf / .npy, 32 kanały EEG, 250 Hz)."""

    dataset_name = "faced"
    default_sfreq = 250.0
    n_eeg_channels = 32

    def _find_files(self) -> list[Path]:
        for pattern in ("*.pkl", "*.mat", "*.edf", "*.bdf", "*.npy"):
            matches = sorted(p for p in self.root_dir.rglob(pattern) if not p.name.startswith("."))
            if matches:
                return matches
        raise FileNotFoundError(
            f"Brak plików sygnałowych FACED (.pkl/.mat/.edf/.bdf/.npy) w {self.root_dir}"
        )

    def iter_raw_signals(
        self,
        max_files: int | None = None,
    ) -> Iterator[tuple[Float32Array, float]]:
        files = self._find_files()
        if max_files is not None:
            files = files[:max_files]

        for path in files:
            ext = path.suffix.lower()
            if ext in (".edf", ".bdf"):
                yield _read_mne_eeg(path)
            elif ext == ".pkl":
                with path.open("rb") as fh:
                    arr = np.asarray(pickle.load(fh), dtype=np.float32)
                if arr.ndim == 3:
                    for trial in arr:
                        yield _ensure_channel_first(trial, self.n_eeg_channels), self.default_sfreq
                else:
                    yield _ensure_channel_first(arr, self.n_eeg_channels), self.default_sfreq
            elif ext == ".npy":
                arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
                if arr.ndim == 3:
                    for trial in arr:
                        yield _ensure_channel_first(trial, self.n_eeg_channels), self.default_sfreq
                else:
                    yield _ensure_channel_first(arr, self.n_eeg_channels), self.default_sfreq
            elif ext == ".mat":
                mat = loadmat(path)
                for key, val in mat.items():
                    if key.startswith("__") or not isinstance(val, np.ndarray):
                        continue
                    if val.ndim == 3:
                        for trial in val:
                            yield (
                                _ensure_channel_first(trial, self.n_eeg_channels),
                                self.default_sfreq,
                            )
                        break
                    if val.ndim == 2:
                        yield _ensure_channel_first(val, self.n_eeg_channels), self.default_sfreq
                        break


class EmoEEGMCAdapter(BaseEEGAdapter):
    """Adapter dla EmoEEG-MC (OpenNeuro BIDS .edf/.bdf lub derivatives .npy/.mat, 64 ch, 250 Hz)."""

    dataset_name = "emoeeg-mc"
    default_sfreq = 250.0
    n_eeg_channels = 64

    def _find_files(self) -> list[Path]:
        for pattern in ("*_eeg.edf", "*.edf", "*.bdf", "*_filtered.npy", "*.npy", "*.mat"):
            matches = sorted(p for p in self.root_dir.rglob(pattern) if not p.name.startswith("."))
            if matches:
                return matches
        raise FileNotFoundError(
            f"Brak plików sygnałowych EmoEEG-MC (.edf/.bdf/.npy/.mat) w {self.root_dir}"
        )

    def iter_raw_signals(
        self,
        max_files: int | None = None,
    ) -> Iterator[tuple[Float32Array, float]]:
        files = self._find_files()
        if max_files is not None:
            files = files[:max_files]

        for path in files:
            ext = path.suffix.lower()
            if ext in (".edf", ".bdf"):
                yield _read_mne_eeg(path)
            elif ext == ".npy":
                arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
                if arr.ndim == 3:
                    for trial in arr:
                        yield _ensure_channel_first(trial, self.n_eeg_channels), self.default_sfreq
                else:
                    yield _ensure_channel_first(arr, self.n_eeg_channels), self.default_sfreq
            elif ext == ".mat":
                mat = loadmat(path)
                for key, val in mat.items():
                    if key.startswith("__") or not isinstance(val, np.ndarray):
                        continue
                    if val.ndim == 3:
                        for trial in val:
                            yield (
                                _ensure_channel_first(trial, self.n_eeg_channels),
                                self.default_sfreq,
                            )
                        break
                    if val.ndim == 2:
                        yield _ensure_channel_first(val, self.n_eeg_channels), self.default_sfreq
                        break


ADAPTER_REGISTRY: dict[str, type[BaseEEGAdapter]] = {
    "deap": DEAPAdapter,
    "seed": SEEDAdapter,
    "seed-iv": SEEDIVAdapter,
    "seed_iv": SEEDIVAdapter,
    "faced": FACEDAdapter,
    "emoeeg-mc": EmoEEGMCAdapter,
    "emoeeg_mc": EmoEEGMCAdapter,
    "dreamer": DREAMERAdapter,
}


def get_adapter(name: str, root_dir: str | Path, **kwargs: Any) -> BaseEEGAdapter:
    """Tworzy adapter po nazwie zbioru."""
    key = name.strip().lower()
    if key not in ADAPTER_REGISTRY:
        supported = ", ".join(sorted({"deap", "seed", "seed-iv", "faced", "emoeeg-mc", "dreamer"}))
        raise KeyError(f"Nieznany zbiór {name!r}. Obsługiwane: {supported}")
    return ADAPTER_REGISTRY[key](root_dir=root_dir, **kwargs)


def load_unified_dataset(
    name: str,
    root_dir: str | Path,
    config: UnificationConfig | None = None,
    *,
    max_files: int | None = None,
    **adapter_kwargs: Any,
) -> Float32Array:
    """Wczytuje dowolny z 6 zbiorów EEG w ujednoliconym formacie ``(N, C, T)`` ``float32``."""
    adapter = get_adapter(name, root_dir, **adapter_kwargs)
    return adapter.load_unified(config=config, max_files=max_files)
