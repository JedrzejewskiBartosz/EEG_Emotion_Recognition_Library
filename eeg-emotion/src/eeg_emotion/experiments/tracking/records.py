"""Standardized representation of experiment runs and their results."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from statistics import fmean, stdev
from typing import Any

from ..configurations import ExperimentConfig, ExperimentConfigurationError
from .exceptions import RecordValidationError
from .serialization import to_json_value

RECORD_SCHEMA_VERSION = "1.0"

RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

STATUSES = ("completed", "failed")

EVALUATION_LEVELS = ("trial", "window")

# Dataset parameters that describe where data lives, not what the data is.
_LOCATION_PARAMETERS = {"data_path"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordValidationError(message)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _set_json(instance: Any, name: str) -> Any:
    """Replace a field of a frozen dataclass with its JSON-compatible copy."""

    value = to_json_value(getattr(instance, name), name)
    object.__setattr__(instance, name, value)
    return value


def _fingerprint(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build(cls: type, data: Any, path: str) -> Any:
    """Construct a record dataclass from a mapping, rejecting unknown or missing fields."""

    _require(isinstance(data, Mapping), f"{path}: expected a mapping.")

    try:
        return cls(**data)
    except TypeError as exc:
        raise RecordValidationError(f"{path}: {exc}") from exc


def _check_metrics(metrics: Any, path: str) -> None:
    _require(isinstance(metrics, dict), f"{path}: expected a mapping.")

    for name, value in metrics.items():
        _require(
            value is None or (isinstance(value, int | float) and not isinstance(value, bool)),
            f"{path}.{name}: expected a number or None.",
        )


def _check_confusion_matrix(matrix: Any, labels: list | None, path: str) -> None:
    if matrix is None:
        return

    if labels is None:
        raise RecordValidationError(f"{path}: class_labels are required with a confusion matrix.")

    size = len(labels)

    _require(
        isinstance(matrix, list)
        and len(matrix) == size
        and all(isinstance(row, list) and len(row) == size for row in matrix),
        f"{path}: expected a {size} x {size} matrix.",
    )
    _require(
        all(_is_count(cell) for row in matrix for cell in row),
        f"{path}: entries must be non-negative integer counts.",
    )


def _summarize(rows: list) -> dict[str, dict[str, float | int | None]]:
    summary = {}

    for name in sorted({name for row in rows for name in row}):
        values = [value for row in rows if (value := row.get(name)) is not None]
        summary[name] = {
            "mean": fmean(values) if values else None,
            "std": stdev(values) if len(values) > 1 else None,
            "n": len(values),
        }

    return summary


@dataclass(frozen=True)
class DatasetInfo:
    """
    Identity of the data a run actually used.

    Parameters
    ----------
    name:
        Dataset identifier; must match ``config.dataset.name``.
    version:
        Release or revision of the dataset, e.g. ``"data_preprocessed_python"``.
    checksum:
        Optional digest of the data files or of a manifest listing them.
    label_mapping:
        How original labels were turned into task labels, e.g.
        ``{"low": "valence < 5", "high": "valence >= 5"}``. Required for
        completed classification runs.
    details:
        Additional information, e.g. participant count or sampling rate.
    """

    name: str
    version: str
    checksum: str | None = None
    label_mapping: Mapping[str, Any] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        _require(_is_text(self.name), "dataset.name: must be a non-empty string.")
        _require(_is_text(self.version), "dataset.version: must be a non-empty string.")
        _require(
            self.checksum is None or _is_text(self.checksum),
            "dataset.checksum: expected a non-empty string or None.",
        )
        for name in ("label_mapping", "details"):
            _require(
                isinstance(_set_json(self, name), dict), f"dataset.{name}: expected a mapping."
            )


@dataclass(frozen=True)
class FoldResult:
    """
    Outcome of one outer evaluation fold.

    Parameters
    ----------
    fold_id:
        Identifier that is unique within the run.
    metrics:
        Metric name to value. ``None`` marks an undefined value, such as
        ROC-AUC on a test set containing a single class.
    window_metrics:
        Optional window-level diagnostics of a trial-level evaluation.
    train_groups, test_groups:
        Identifiers of the held-out units (participants, trials, stimuli, ...).
        The two sets must be disjoint.
    selected_hyperparameters:
        Values chosen by the inner loop of nested cross-validation.
    confusion_matrix:
        Counts with true classes in rows, ordered as ``class_labels``.
    """

    fold_id: str
    metrics: Mapping[str, float | None]
    train_groups: tuple[str, ...] = ()
    test_groups: tuple[str, ...] = ()
    n_train_samples: int | None = None
    n_test_samples: int | None = None
    selected_hyperparameters: Mapping[str, Any] = field(default_factory=dict)
    confusion_matrix: list[list[int]] | None = None
    window_metrics: Mapping[str, float | None] = field(default_factory=dict)

    def __post_init__(self):
        _require(_is_text(self.fold_id), "fold_id: must be a non-empty string.")
        path = f"fold '{self.fold_id}'"

        for name in ("metrics", "window_metrics"):
            _check_metrics(_set_json(self, name), f"{path}.{name}")

        for name in ("train_groups", "test_groups"):
            groups = _set_json(self, name)
            _require(
                isinstance(groups, list) and all(_is_text(group) for group in groups),
                f"{path}.{name}: expected a list of non-empty strings.",
            )
            object.__setattr__(self, name, tuple(groups))

        overlap = set(self.train_groups) & set(self.test_groups)
        _require(not overlap, f"{path}: groups in both train and test: {sorted(overlap)}.")

        for name in ("n_train_samples", "n_test_samples"):
            value = _set_json(self, name)
            _require(value is None or _is_count(value), f"{path}.{name}: expected a count.")

        _require(
            isinstance(_set_json(self, "selected_hyperparameters"), dict),
            f"{path}.selected_hyperparameters: expected a mapping.",
        )
        _set_json(self, "confusion_matrix")


@dataclass(frozen=True)
class EvaluationResult:
    """
    Results of a run, together with what is needed to interpret them.

    Parameters
    ----------
    level:
        Unit the metrics were computed on: ``"trial"`` or ``"window"``.
    folds:
        Per-fold results.
    class_labels:
        Class order used by confusion matrices; ``None`` for regression.
    label_source:
        Origin of the targets, e.g. ``"stimulus_assigned"`` or ``"self_report"``.
    aggregate_metrics:
        Metrics computed over pooled predictions, if any. Per-fold mean and
        standard deviation are derived by :meth:`fold_summary`.
    participant_metrics:
        Participant identifier to metrics.
    """

    level: str
    folds: tuple[FoldResult, ...] = ()
    class_labels: list | None = None
    label_source: str | None = None
    aggregate_metrics: Mapping[str, float | None] = field(default_factory=dict)
    participant_metrics: Mapping[str, Mapping[str, float | None]] = field(default_factory=dict)
    confusion_matrix: list[list[int]] | None = None

    def __post_init__(self):
        _require(self.level in EVALUATION_LEVELS, f"level: expected one of {EVALUATION_LEVELS}.")

        folds = tuple(self.folds)
        _require(all(isinstance(fold, FoldResult) for fold in folds), "folds: expected FoldResult.")
        _require(len({fold.fold_id for fold in folds}) == len(folds), "folds: duplicate fold_id.")
        _require(
            self.level == "trial" or not any(fold.window_metrics for fold in folds),
            "window_metrics: only for trial-level results; otherwise use metrics.",
        )
        object.__setattr__(self, "folds", folds)

        labels = _set_json(self, "class_labels")
        _require(labels is None or isinstance(labels, list), "class_labels: expected a list.")
        _require(
            self.label_source is None or _is_text(self.label_source),
            "label_source: expected a non-empty string or None.",
        )

        _check_metrics(_set_json(self, "aggregate_metrics"), "aggregate_metrics")

        participants = _set_json(self, "participant_metrics")
        _require(isinstance(participants, dict), "participant_metrics: expected a mapping.")
        for participant, metrics in participants.items():
            _check_metrics(metrics, f"participant_metrics.{participant}")

        _check_confusion_matrix(_set_json(self, "confusion_matrix"), labels, "confusion_matrix")
        for fold in folds:
            _check_confusion_matrix(
                fold.confusion_matrix, labels, f"fold '{fold.fold_id}'.confusion_matrix"
            )

    def fold_summary(self) -> dict[str, dict[str, float | int | None]]:
        """
        Mean, sample standard deviation and count of each metric across folds.

        Folds where a metric is ``None`` or absent are excluded, so ``n`` shows
        how many folds contributed.
        """

        return _summarize([fold.metrics for fold in self.folds])

    def window_summary(self) -> dict[str, dict[str, float | int | None]]:
        """Like :meth:`fold_summary`, for the window-level diagnostics."""

        return _summarize([fold.window_metrics for fold in self.folds])

    def participant_summary(self) -> dict[str, dict[str, float | int | None]]:
        """Like :meth:`fold_summary`, but across participants."""

        return _summarize(list(self.participant_metrics.values()))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationResult:
        _require(isinstance(data, Mapping), "result: expected a mapping.")
        folds = tuple(_build(FoldResult, fold, "result.folds") for fold in data.get("folds", []))
        return _build(cls, {**data, "folds": folds}, "result")


@dataclass(frozen=True)
class ResourceMetrics:
    """
    Cost of a run. Unmeasured values are ``None``.

    Times are in seconds. ``peak_memory_bytes`` is the high-water mark of the
    whole process, not of this run alone.
    """

    wall_time_seconds: float | None = None
    preprocessing_seconds: float | None = None
    feature_extraction_seconds: float | None = None
    training_seconds: float | None = None
    prediction_latency_seconds: float | None = None
    peak_memory_bytes: int | None = None
    n_parameters: int | None = None
    feature_dimensions: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for item in fields(self):
            value = _set_json(self, item.name)

            if item.name == "extra":
                _require(isinstance(value, dict), "resources.extra: expected a mapping.")
            elif value is not None:
                _require(
                    isinstance(value, int | float) and not isinstance(value, bool) and value >= 0,
                    f"resources.{item.name}: must be a non-negative number.",
                )


@dataclass(frozen=True)
class RunRecord:
    """
    Complete, self-contained record of one execution of an experiment.

    ``config`` is stored as a plain dictionary snapshot, so later changes to
    the original object cannot alter the record. Use
    :meth:`experiment_config` to obtain it as an ``ExperimentConfig``.
    """

    run_id: str
    config: Mapping[str, Any]
    dataset: DatasetInfo
    status: str
    started_at: str
    finished_at: str
    result: EvaluationResult | None = None
    resources: ResourceMetrics = field(default_factory=ResourceMetrics)
    seeds: Mapping[str, int] = field(default_factory=dict)
    environment: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    notes: str | None = None
    schema_version: str = RECORD_SCHEMA_VERSION

    def __post_init__(self):
        _require(
            self.schema_version == RECORD_SCHEMA_VERSION,
            f"schema_version: unsupported version '{self.schema_version}'.",
        )
        _require(
            isinstance(self.run_id, str) and bool(RUN_ID_PATTERN.fullmatch(self.run_id)),
            f"run_id: invalid identifier {self.run_id!r}.",
        )
        _require(isinstance(self.dataset, DatasetInfo), "dataset: expected DatasetInfo.")
        _require(
            isinstance(self.resources, ResourceMetrics), "resources: expected ResourceMetrics."
        )

        config = _set_json(self, "config")
        try:
            validated = ExperimentConfig.from_dict(config)
        except ExperimentConfigurationError as exc:
            raise RecordValidationError(f"config: {exc}") from exc
        object.__setattr__(self, "config", validated.to_dict())
        _require(
            self.dataset.name == validated.dataset.name,
            f"dataset.name: '{self.dataset.name}' differs from the configured "
            f"'{validated.dataset.name}'.",
        )

        seeds = _set_json(self, "seeds")
        _require(
            isinstance(seeds, dict) and all(_is_count(seed) for seed in seeds.values()),
            "seeds: expected a mapping of names to non-negative integers.",
        )
        _require(
            isinstance(_set_json(self, "environment"), dict), "environment: expected a mapping."
        )

        times = []
        for name in ("started_at", "finished_at"):
            try:
                time = datetime.fromisoformat(getattr(self, name))
            except (TypeError, ValueError) as exc:
                raise RecordValidationError(f"{name}: expected an ISO 8601 timestamp.") from exc
            _require(time.tzinfo is not None, f"{name}: timezone is required.")
            times.append(time)
        _require(times[1] >= times[0], "finished_at: precedes started_at.")

        _require(self.status in STATUSES, f"status: expected one of {STATUSES}.")
        if self.status == "completed":
            if not isinstance(self.result, EvaluationResult):
                raise RecordValidationError("result: required when completed.")
            _require(self.error is None, "error: must be None when completed.")
            _require(
                self.result.class_labels is None or bool(self.dataset.label_mapping),
                "dataset.label_mapping: required for classification runs.",
            )
        else:
            _require(_is_text(self.error), "error: required when failed.")
            _require(
                self.result is None or isinstance(self.result, EvaluationResult),
                "result: expected EvaluationResult or None.",
            )

    def experiment_config(self) -> ExperimentConfig:
        """Return the configuration needed to run this experiment again."""

        return ExperimentConfig.from_dict(self.config)

    def config_fingerprint(self) -> str:
        """
        Digest of everything in the configuration that can affect results.

        The experiment name, description, metadata and data location are ignored.
        """

        relevant = {
            key: value
            for key, value in self.config.items()
            if key not in {"name", "description", "metadata"}
        }
        relevant["dataset"] = self._dataset_selection()
        return _fingerprint(relevant)

    def partition_fingerprint(self) -> str | None:
        """
        Digest of the data, labels and outer partitions that were evaluated.

        Runs with equal fingerprints were scored on the same test sets and can
        be compared pairwise. Returns ``None`` if that cannot be verified
        because there is no result or a fold lacks its test groups.
        """

        result = self.result
        if result is None or not result.folds or not all(f.test_groups for f in result.folds):
            return None

        folds = sorted(
            [sorted(set(fold.train_groups)), sorted(set(fold.test_groups))] for fold in result.folds
        )

        return _fingerprint(
            {
                "dataset": self._dataset_selection(),
                "version": self.dataset.version,
                "checksum": self.dataset.checksum,
                "label_mapping": self.dataset.label_mapping,
                "level": result.level,
                "class_labels": result.class_labels,
                "label_source": result.label_source,
                "folds": folds,
            }
        )

    def comparable_with(self, other: RunRecord) -> bool:
        """
        Whether two runs can be compared as a controlled experiment.

        Both must be completed, share the partition fingerprint and have equal
        values for every seed name they both report.
        """

        fingerprint = self.partition_fingerprint()
        shared = self.seeds.keys() & other.seeds.keys()

        return (
            self.status == other.status == "completed"
            and fingerprint is not None
            and fingerprint == other.partition_fingerprint()
            and all(self.seeds[name] == other.seeds[name] for name in shared)
        )

    def _dataset_selection(self) -> dict:
        dataset = self.config["dataset"]
        parameters = {
            key: value
            for key, value in dataset["parameters"].items()
            if key not in _LOCATION_PARAMETERS
        }
        return {"name": dataset["name"], "parameters": parameters}

    def to_dict(self) -> dict:
        """Convert the record into a serializable dictionary."""

        return asdict(self) | {"result": _result_to_dict(self.result)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunRecord:
        """Construct and validate a record from a dictionary."""

        _require(isinstance(data, Mapping), "record: expected a mapping.")
        values = dict(data)

        if "dataset" in values:
            values["dataset"] = _build(DatasetInfo, values["dataset"], "dataset")
        if "resources" in values:
            values["resources"] = _build(ResourceMetrics, values["resources"], "resources")
        if values.get("result") is not None:
            values["result"] = EvaluationResult.from_dict(values["result"])

        return _build(cls, values, "record")


def _result_to_dict(result: EvaluationResult | None) -> dict | None:
    if result is None:
        return None

    # JSON has no tuples; store lists so that round trips compare equal.
    return to_json_value(asdict(result), "result")
