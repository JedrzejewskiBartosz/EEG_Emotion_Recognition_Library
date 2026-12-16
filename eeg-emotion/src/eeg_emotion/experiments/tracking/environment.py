"""Capture of the software and hardware context of a run."""

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from ... import __version__

TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "mne",
    "torch",
    "braindecode",
    "PyWavelets",
    "tensorly",
    "pyriemann",
)


def _package_versions() -> dict[str, str]:
    versions = {}

    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue

    return versions


def _git(directory: Path, *arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    return completed.stdout.strip()


def capture_environment(code_dir: str | os.PathLike | None = None) -> dict:
    """
    Describe the current execution environment.

    Parameters
    ----------
    code_dir:
        Directory inside the git repository holding the experiment code.
        Defaults to the current working directory.

    Returns
    -------
    dict
        ``git_commit`` and ``git_dirty`` are ``None`` outside a repository.
    """

    directory = Path(code_dir) if code_dir is not None else Path.cwd()
    commit = _git(directory, "rev-parse", "HEAD")
    status = _git(directory, "status", "--porcelain") if commit else None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "library_version": __version__,
        "packages": _package_versions(),
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }
