"""Serwis pobierania i wczytywania zbiorów EEG z wykrywaniem lokalnych plików."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from eeg_emotion.data.adapters import load_unified_dataset
from eeg_emotion.data.unify import Float32Array, UnificationConfig

if TYPE_CHECKING:
    from eeg_emotion.experiments.configurations.schema import DatasetConfig

Provider = Literal["kagglehub", "huggingface", "openneuro", "url"]

# Domyślny katalog na dane w projekcie: eeg-emotion/datasets (ignorowany w eeg-emotion/.gitignore).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets"

_SIGNAL_PATTERNS: tuple[str, ...] = (
    "*.dat",
    "*.mat",
    "*.edf",
    "*.bdf",
    "*.fif",
    "*.npy",
    "*.pkl",
)


@dataclass(frozen=True)
class DatasetSource:
    """Opis zdalnego i lokalnego położenia pojedynczego zbioru EEG."""

    canonical_name: str
    provider: Provider
    source_id: str
    local_dir_name: str


DATASET_SOURCES: dict[str, DatasetSource] = {
    "deap": DatasetSource(
        canonical_name="deap",
        provider="kagglehub",
        source_id="manh123df/deap-dataset",
        local_dir_name="DEAP",
    ),
    "seed": DatasetSource(
        canonical_name="seed",
        provider="kagglehub",
        source_id="davideriva/seed-dataset",
        local_dir_name="SEED",
    ),
    "seed-iv": DatasetSource(
        canonical_name="seed-iv",
        provider="kagglehub",
        source_id="phhasian0710/seed-iv",
        local_dir_name="SEED-IV",
    ),
    "dreamer": DatasetSource(
        canonical_name="dreamer",
        provider="kagglehub",
        source_id="phhasian0710/dreamer",
        local_dir_name="DREAMER",
    ),
    "faced": DatasetSource(
        canonical_name="faced",
        provider="huggingface",
        source_id="braindecode/faced",
        local_dir_name="FACED",
    ),
    "emoeeg-mc": DatasetSource(
        canonical_name="emoeeg-mc",
        provider="openneuro",
        source_id="ds005540",
        local_dir_name="EmoEEG-MC",
    ),
}

_ALIASES: dict[str, str] = {
    "seed_iv": "seed-iv",
    "emoeeg_mc": "emoeeg-mc",
}


def normalize_dataset_name(name: str) -> str:
    """Normalizuje nazwę zbioru do kanonicznego klucza w ``DATASET_SOURCES``."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in DATASET_SOURCES:
        supported = ", ".join(sorted(DATASET_SOURCES))
        raise KeyError(f"Nieznany zbiór {name!r}. Obsługiwane: {supported}")
    return key


def _has_signal_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(next(directory.rglob(pattern), None) is not None for pattern in _SIGNAL_PATTERNS)


class DatasetImportService:
    """Zarządza lokalnym pobieraniem, wykrywaniem i zunifikowanym wczytywaniem zbiorów EEG.

    Domyślnie przechowuje dane w ``eeg-emotion/datasets/`` (katalog ignorowany w ``.gitignore``).
    Przed pobraniem zawsze sprawdza, czy zbiór istnieje już lokalnie — jeśli tak, pomija pobieranie.
    """

    def __init__(self, datasets_dir: str | Path | None = None) -> None:
        self.datasets_dir = (
            Path(datasets_dir).expanduser().resolve()
            if datasets_dir is not None
            else DEFAULT_DATASETS_DIR
        )

    def _candidate_local_paths(self, source: DatasetSource) -> list[Path]:
        candidates = [
            self.datasets_dir / source.local_dir_name,
            self.datasets_dir / source.canonical_name,
        ]
        if source.provider == "kagglehub" and "/" in source.source_id:
            owner, slug = source.source_id.split("/", 1)
            candidates.append(self.datasets_dir / "kagglehub" / "datasets" / owner / slug)
        return candidates

    def find_local_path(self, name: str) -> Path | None:
        """Zwraca ścieżkę do już pobranego zbioru lub ``None``, jeśli nie istnieje lokalnie."""
        source = DATASET_SOURCES[normalize_dataset_name(name)]
        for candidate in self._candidate_local_paths(source):
            if _has_signal_files(candidate):
                return candidate
        return None

    def is_downloaded(self, name: str) -> bool:
        """Sprawdza, czy zbiór ma już lokalne pliki sygnałowe w ``datasets_dir``."""
        return self.find_local_path(name) is not None

    def ensure_dataset(
        self,
        name: str,
        *,
        force_download: bool = False,
        source_id: str | None = None,
        provider: Provider | None = None,
    ) -> Path:
        """Zwraca lokalną ścieżkę zbioru; pobiera go tylko wtedy, gdy jeszcze nie istnieje."""
        key = normalize_dataset_name(name)
        source = DATASET_SOURCES[key]

        if not force_download:
            existing = self.find_local_path(key)
            if existing is not None:
                return existing

        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        chosen_provider = provider or source.provider
        chosen_source = source_id or source.source_id

        if chosen_provider == "kagglehub":
            return self._download_kaggle(chosen_source)
        if chosen_provider == "huggingface":
            return self._download_huggingface(chosen_source, source.local_dir_name)
        if chosen_provider == "openneuro":
            return self._download_openneuro(chosen_source, source.local_dir_name)
        if chosen_provider == "url":
            return self._download_url(chosen_source, f"{source.local_dir_name}.zip")

        raise ValueError(f"Nieobsługiwany provider: {chosen_provider!r}")

    def _download_kaggle(self, dataset_slug: str) -> Path:
        os.environ["KAGGLEHUB_CACHE"] = str(self.datasets_dir / "kagglehub")
        try:
            import kagglehub  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Pobieranie z Kaggle wymaga pakietu 'kagglehub' (pip install -e '.[download]')."
            ) from exc
        return Path(kagglehub.dataset_download(dataset_slug))

    def _download_huggingface(self, repo_id: str, local_dir_name: str) -> Path:
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Pobieranie z Hugging Face wymaga 'huggingface-hub' (pip install -e '.[download]')."
            ) from exc

        local_dir = self.datasets_dir / local_dir_name
        path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
            ignore_patterns=["*.md", "*.txt"],
        )
        return Path(path)

    def _download_openneuro(self, dataset_id: str, local_dir_name: str) -> Path:
        try:
            import openneuro  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Pobieranie z OpenNeuro wymaga 'openneuro-py' (pip install -e '.[download]')."
            ) from exc

        local_dir = self.datasets_dir / local_dir_name
        local_dir.mkdir(parents=True, exist_ok=True)
        openneuro.download(dataset=dataset_id, target_dir=local_dir)
        return local_dir

    def _download_url(self, url: str, filename: str) -> Path:
        try:
            import requests  # type: ignore[import-not-found]
            from tqdm import tqdm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Pobieranie z URL wymaga pakietów 'requests' i 'tqdm' "
                "(pip install -e '.[download]')."
            ) from exc

        dest = self.datasets_dir / filename
        if dest.exists():
            return dest

        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        with (
            dest.open("wb") as fh,
            tqdm(
                desc=filename,
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar,
        ):
            for chunk in response.iter_content(chunk_size=1024 * 64):
                bar.update(fh.write(chunk))
        return dest

    def load(
        self,
        name: str,
        config: UnificationConfig | None = None,
        *,
        auto_download: bool = True,
        max_files: int | None = None,
        **adapter_kwargs: Any,
    ) -> Float32Array:
        """Wczytuje zbiór jako ``(N, C, T)`` ``float32`` (pobiera automatycznie tylko gdy brak)."""
        key = normalize_dataset_name(name)
        local_path = self.find_local_path(key)
        if local_path is None:
            if not auto_download:
                raise FileNotFoundError(
                    f"Zbiór {key!r} nie został znaleziony w {self.datasets_dir}. "
                    "Ustaw auto_download=True lub wywołaj ensure_dataset()."
                )
            local_path = self.ensure_dataset(key)
        return load_unified_dataset(
            key,
            local_path,
            config=config,
            max_files=max_files,
            **adapter_kwargs,
        )

    def load_from_config(
        self,
        dataset_config: DatasetConfig,
        unification: UnificationConfig | None = None,
        *,
        auto_download: bool = True,
        max_files: int | None = None,
    ) -> Float32Array:
        """Wczytuje zbiór na podstawie ``DatasetConfig`` z konfiguracji eksperymentu."""
        custom_path = dataset_config.parameters.get("data_path")
        if custom_path is not None:
            resolved = Path(str(custom_path)).expanduser()
            if not resolved.is_absolute():
                resolved = (PROJECT_ROOT / resolved).resolve()
            if _has_signal_files(resolved):
                return load_unified_dataset(
                    dataset_config.name,
                    resolved,
                    config=unification,
                    max_files=max_files,
                )

        return self.load(
            dataset_config.name,
            config=unification,
            auto_download=auto_download,
            max_files=max_files,
        )


def ensure_dataset(
    name: str,
    *,
    datasets_dir: str | Path | None = None,
    force_download: bool = False,
) -> Path:
    """Skrótowa funkcja sprawdzająca obecność zbioru i pobierająca go w razie potrzeby."""
    return DatasetImportService(datasets_dir=datasets_dir).ensure_dataset(
        name,
        force_download=force_download,
    )
