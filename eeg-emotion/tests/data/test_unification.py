"""Testy jednostkowe unifikacji sygnałów EEG i adapterów 6 zbiorów."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from eeg_emotion.data import (
    UnificationConfig,
    align_channels,
    fit_window,
    load_unified_dataset,
    normalize_per_channel,
    resample_eeg,
    unify_signal,
    unify_signals,
)


def test_resample_eeg_changes_length_proportionally() -> None:
    rng = np.random.default_rng(42)
    sig = rng.standard_normal((14, 1000)).astype(np.float32)  # 5s @ 200 Hz

    out = resample_eeg(sig, source_sfreq=200.0, target_sfreq=128.0)
    assert out.dtype == np.float32
    assert out.shape == (14, 640)  # 5s @ 128 Hz


def test_align_channels_crop_subset_and_pad() -> None:
    sig_32 = np.arange(32 * 10, dtype=np.float32).reshape(32, 10)
    cropped = align_channels(sig_32, target_channels=14)
    assert cropped.shape == (14, 10)
    assert np.array_equal(cropped, sig_32[:14])

    subset = align_channels(sig_32, target_channels=4, channel_indices=[0, 5, 10, 15])
    assert subset.shape == (4, 10)
    assert np.array_equal(subset[1], sig_32[5])

    sig_14 = np.ones((14, 10), dtype=np.float32)
    padded = align_channels(sig_14, target_channels=32)
    assert padded.shape == (32, 10)
    assert np.all(padded[:14] == 1.0)
    assert np.all(padded[14:] == 0.0)


def test_fit_window_crop_slice_and_pad() -> None:
    sig = np.ones((14, 600), dtype=np.float32)

    cropped = fit_window(sig, window_samples=256, mode="crop")
    assert cropped.shape == (14, 256)
    assert cropped.dtype == np.float32

    sliced = fit_window(sig, window_samples=256, mode="slice")
    assert sliced.shape == (2, 14, 256)  # floor(600 / 256) = 2

    sliced_overlap = fit_window(sig, window_samples=256, mode="slice", step_samples=128)
    assert sliced_overlap.shape == (3, 14, 256)  # starts: 0, 128, 256

    short = np.full((14, 100), 3.0, dtype=np.float32)
    padded_crop = fit_window(short, window_samples=256, mode="crop")
    assert padded_crop.shape == (14, 256)
    assert np.all(padded_crop[:, :100] == 3.0)
    assert np.all(padded_crop[:, 100:] == 0.0)

    padded_slice = fit_window(short, window_samples=256, mode="slice")
    assert padded_slice.shape == (1, 14, 256)


def test_normalize_per_channel_exact_formula_and_zero_channel_safe() -> None:
    sig = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 0.0],  # kanał dopadowany zerami
        ],
        dtype=np.float32,
    )
    norm = normalize_per_channel(sig, eps=1e-6)
    assert norm.dtype == np.float32
    assert np.isfinite(norm).all()
    assert abs(float(norm[0].mean())) < 1e-5
    assert abs(float(norm[0].std()) - 1.0) < 1e-4
    assert np.all(norm[1] == 0.0)


def test_unify_signal_and_batch_contract() -> None:
    rng = np.random.default_rng(0)
    cfg = UnificationConfig(
        target_sfreq=128.0,
        target_channels=14,
        window_samples=256,
        window_mode="crop",
        normalize=True,
    )
    raw = rng.standard_normal((32, 500)).astype(np.float64)
    single = unify_signal(raw, source_sfreq=250.0, config=cfg)
    assert single.shape == (14, 256)
    assert single.dtype == np.float32

    batch = unify_signals([raw, raw], source_sfreq=250.0, config=cfg)
    assert batch.shape == (2, 14, 256)
    assert batch.dtype == np.float32


def test_all_six_adapters_produce_identical_unified_shape(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    cfg = UnificationConfig(
        target_sfreq=128.0,
        target_channels=14,
        window_samples=256,
        window_mode="crop",
        normalize=True,
    )

    # 1. DEAP (.dat): (2 trials, 40 ch, 5s @ 128 Hz)
    deap_dir = tmp_path / "deap"
    deap_dir.mkdir()
    with (deap_dir / "s01.dat").open("wb") as fh:
        pickle.dump(
            {
                "data": rng.standard_normal((2, 40, 128 * 5)).astype(np.float32),
                "labels": np.zeros((2, 4), dtype=np.float32),
            },
            fh,
        )

    # 2. SEED (.mat): 62 ch @ 200 Hz
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    savemat(
        seed_dir / "1_20131027.mat",
        {
            "djc_eeg1": rng.standard_normal((62, 600)).astype(np.float32),
            "djc_eeg2": rng.standard_normal((62, 600)).astype(np.float32),
        },
    )

    # 3. SEED-IV (.mat w eeg_raw_data/1): 62 ch @ 200 Hz
    seed_iv_dir = tmp_path / "seed_iv" / "eeg_raw_data" / "1"
    seed_iv_dir.mkdir(parents=True)
    savemat(
        seed_iv_dir / "1_20160518.mat",
        {
            "cz_eeg1": rng.standard_normal((62, 600)).astype(np.float32),
            "cz_eeg2": rng.standard_normal((62, 600)).astype(np.float32),
        },
    )

    # 4. DREAMER (DREAMER.mat): 14 ch @ 128 Hz, kształt (T, 14)
    dreamer_dir = tmp_path / "dreamer"
    dreamer_dir.mkdir()
    subj_struct = {
        "EEG": {
            "stimuli": np.array(
                [
                    rng.standard_normal((400, 14)).astype(np.float32),
                    rng.standard_normal((400, 14)).astype(np.float32),
                ],
                dtype=object,
            ),
        },
    }
    savemat(
        dreamer_dir / "DREAMER.mat",
        {"DREAMER": {"EEG_SamplingRate": 128.0, "Data": np.array([subj_struct], dtype=object)}},
    )

    # 5. FACED (.pkl): (2 trials, 32 ch, 500 samples @ 250 Hz)
    faced_dir = tmp_path / "faced"
    faced_dir.mkdir()
    with (faced_dir / "sub000.pkl").open("wb") as fh:
        pickle.dump(rng.standard_normal((2, 32, 500)).astype(np.float32), fh)

    # 6. EmoEEG-MC (.npy): (2 trials, 64 ch, 500 samples @ 250 Hz)
    emoeeg_dir = tmp_path / "emoeeg_mc"
    emoeeg_dir.mkdir()
    np.save(
        emoeeg_dir / "sub-01_filtered.npy",
        rng.standard_normal((2, 64, 500)).astype(np.float32),
    )

    datasets = [
        ("deap", deap_dir),
        ("seed", seed_dir),
        ("seed-iv", tmp_path / "seed_iv"),
        ("dreamer", dreamer_dir),
        ("faced", faced_dir),
        ("emoeeg-mc", emoeeg_dir),
    ]

    for name, path in datasets:
        arr = load_unified_dataset(name, path, config=cfg)
        assert arr.shape == (2, 14, 256), f"Niepoprawny kształt dla {name}: {arr.shape}"
        assert arr.dtype == np.float32, f"Niepoprawny dtype dla {name}: {arr.dtype}"
        assert np.isfinite(arr).all(), f"NaN/Inf w danych dla {name}"


def test_unknown_dataset_raises_key_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="Nieznany zbiór"):
        load_unified_dataset("nieistniejacy", tmp_path)
