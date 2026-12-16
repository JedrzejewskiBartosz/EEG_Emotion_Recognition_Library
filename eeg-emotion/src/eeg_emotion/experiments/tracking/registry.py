"""File-based storage and querying of run records."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from .exceptions import (
    RecordExistsError,
    RecordNotFoundError,
    RecordValidationError,
    RegistryError,
)
from .records import RUN_ID_PATTERN, RunRecord


class ExperimentRegistry:
    """
    Append-only store keeping one JSON file per run in a directory.

    Stored records are never overwritten, and separate processes can add runs
    to the same directory.

    Parameters
    ----------
    root:
        Registry directory, created if missing.
    """

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def register(self, record: RunRecord) -> Path:
        """Store a record and return the path of its file."""

        if not isinstance(record, RunRecord):
            raise TypeError("record must be a RunRecord instance.")

        # Validate again: nested dictionaries may have been mutated after construction.
        data = RunRecord.from_dict(record.to_dict()).to_dict()
        content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        path = self._path(record.run_id)

        # Write a temporary file, then hard-link it into place: the link is
        # atomic and fails if the target exists, so no partial or replaced files.
        handle, temporary = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(content + "\n")
            os.link(temporary, path)
        except FileExistsError as exc:
            raise RecordExistsError(f"Run '{record.run_id}' is already registered.") from exc
        except OSError as exc:
            raise RegistryError(f"Could not store run '{record.run_id}': {exc}") from exc
        finally:
            Path(temporary).unlink(missing_ok=True)

        return path

    def get(self, run_id: str) -> RunRecord:
        """Load one record by its run ID."""

        path = self._path(run_id)

        if not path.is_file():
            raise RecordNotFoundError(f"Run '{run_id}' is not registered.")

        try:
            record = RunRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, RecordValidationError) as exc:
            raise RecordValidationError(f"Could not load '{path}': {exc}") from exc

        if record.run_id != run_id:
            raise RecordValidationError(f"'{path}' contains run '{record.run_id}'.")

        return record

    def __iter__(self) -> Iterator[RunRecord]:
        """Yield all records, oldest first."""

        records = [self.get(path.stem) for path in self.root.glob("*.json")]
        records.sort(key=lambda record: (record.started_at, record.run_id))
        return iter(records)

    def find(
        self,
        *,
        experiment: str | None = None,
        dataset: str | None = None,
        dataset_version: str | None = None,
        model: str | None = None,
        status: str | None = None,
        config_fingerprint: str | None = None,
        partition_fingerprint: str | None = None,
    ) -> list[RunRecord]:
        """Return the records matching all given criteria, oldest first."""

        criteria = (
            (experiment, lambda r: r.config["name"]),
            (dataset, lambda r: r.dataset.name),
            (dataset_version, lambda r: r.dataset.version),
            (model, lambda r: r.config["model"]["name"]),
            (status, lambda r: r.status),
            (config_fingerprint, RunRecord.config_fingerprint),
            (partition_fingerprint, RunRecord.partition_fingerprint),
        )

        return [
            record
            for record in self
            if all(wanted is None or value(record) == wanted for wanted, value in criteria)
        ]

    def find_comparable(self, run_id: str) -> list[RunRecord]:
        """
        Return the other runs comparable with ``run_id``, oldest first.

        See :meth:`RunRecord.comparable_with`.
        """

        reference = self.get(run_id)

        return [
            record
            for record in self
            if record.run_id != run_id and reference.comparable_with(record)
        ]

    def summary_rows(self, **criteria) -> list[dict]:
        """
        Flat rows for comparing runs, e.g. with ``csv.DictWriter``.

        Accepts the same criteria as :meth:`find`. Each metric contributes
        ``<name>_mean`` and ``<name>_std`` across folds, plus
        ``<name>_participant_mean``, ``<name>_participant_std`` and
        ``<name>_participant_n`` across participants and ``window_<name>_mean``
        and ``window_<name>_std`` when recorded. All rows have the same keys.
        """

        rows = []

        for record in self.find(**criteria):
            row = {
                "run_id": record.run_id,
                "experiment": record.config["name"],
                "status": record.status,
                "dataset": record.dataset.name,
                "dataset_version": record.dataset.version,
                "model": record.config["model"]["name"],
                "feature_extractor": record.config["feature_extractor"]["name"],
                "evaluation": record.config["evaluation"]["strategy"],
                "level": record.result.level if record.result else None,
                "random_seed": record.config["random_seed"],
                "partition_fingerprint": record.partition_fingerprint(),
                "started_at": record.started_at,
                "wall_time_seconds": record.resources.wall_time_seconds,
            }

            if record.result:
                result = record.result
                for prefix, infix, summary in (
                    ("", "", result.fold_summary()),
                    ("", "_participant", result.participant_summary()),
                    ("window_", "", result.window_summary()),
                ):
                    for name, values in summary.items():
                        row[f"{prefix}{name}{infix}_mean"] = values["mean"]
                        row[f"{prefix}{name}{infix}_std"] = values["std"]
                        if infix:
                            row[f"{name}{infix}_n"] = values["n"]

            rows.append(row)

        keys = dict.fromkeys(key for row in rows for key in row)
        return [{key: row.get(key) for key in keys} for row in rows]

    def _path(self, run_id: str) -> Path:
        if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
            raise RecordValidationError(f"run_id: invalid identifier {run_id!r}.")

        return self.root / f"{run_id}.json"
