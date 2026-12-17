"""Przykładowy skrypt korzystający z DatasetImportService do pobrania i podglądu zbiorów."""

from __future__ import annotations

from eeg_emotion.data import DATASET_SOURCES, DatasetImportService, UnificationConfig


def main() -> None:
    service = DatasetImportService()
    cfg = UnificationConfig(
        target_sfreq=128.0,
        target_channels=14,
        window_samples=1280,
        window_mode="crop",
        normalize=True,
    )

    print(f"Katalog zbiorów (ignorowany w git): {service.datasets_dir}\n")
    for name in DATASET_SOURCES:
        already_local = service.is_downloaded(name)
        status = "JUŻ POBRANY (pomijam pobieranie)" if already_local else "POBIERAM..."
        print(f"[{name:9s}] {status}")
        try:
            path = service.ensure_dataset(name)
            sample = service.load(name, config=cfg, auto_download=False, max_files=1)
            print(f"   -> ścieżka: {path}")
            print(f"   -> próbka:  shape={sample.shape}, dtype={sample.dtype}")
        except Exception as exc:
            print(f"   -> błąd:    {exc}")


if __name__ == "__main__":
    main()
