"""Collect execution metadata while an experiment runs."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from ..configurations import ExperimentConfig
from .environment import capture_environment
from .exceptions import RecordValidationError
from .records import DatasetInfo, EvaluationResult, ResourceMetrics, RunRecord
from .registry import ExperimentRegistry

TIMED_STAGES = ("preprocessing", "feature_extraction", "training")


def _peak_memory_bytes() -> int | None:
    try:
        import resource
    except ImportError:  # not available on Windows
        return None

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Linux reports kibibytes, macOS reports bytes.
    return peak if sys.platform == "darwin" else peak * 1024


def _new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


class ActiveRun:
    """Mutable state of a run in progress; see :func:`track_run`."""

    def __init__(self):
        self.run_id = _new_run_id()
        self.result: EvaluationResult | None = None
        self.record: RunRecord | None = None
        self.seeds: dict[str, int] = {}
        self.resources: dict[str, Any] = {}
        self.notes: str | None = None

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """
        Time a pipeline stage. Repeated uses (e.g. once per fold) accumulate.

        ``name`` is one of ``"preprocessing"``, ``"feature_extraction"`` or
        ``"training"``.
        """

        if name not in TIMED_STAGES:
            raise RecordValidationError(f"stage: expected one of {TIMED_STAGES}, got {name!r}.")

        key = f"{name}_seconds"
        start = perf_counter()

        try:
            yield
        finally:
            self.resources[key] = self.resources.get(key, 0.0) + perf_counter() - start


@contextmanager
def track_run(
    registry: ExperimentRegistry,
    config: ExperimentConfig,
    dataset: DatasetInfo,
    *,
    code_dir=None,
    environment: Mapping[str, Any] | None = None,
) -> Iterator[ActiveRun]:
    """
    Record one experiment execution and store it in ``registry``.

    The configuration is snapshotted on entry. Set ``run.result`` inside the
    block; after it exits, ``run.record`` holds the stored record. If the block
    raises, a ``"failed"`` record is stored and the exception propagates.

    This records seeds but does not apply them: the execution code must seed
    its random number generators from ``config.random_seed``. Report any other
    seeds it uses through ``run.seeds``.

    Raises
    ------
    RecordValidationError
        If the block succeeds without a result, or the collected values are
        invalid. Nothing is stored in that case.
    """

    if dataset.name != config.dataset.name:
        raise RecordValidationError(
            f"dataset.name: '{dataset.name}' differs from the configured '{config.dataset.name}'."
        )

    snapshot = config.to_dict()
    seed = config.random_seed
    if environment is None:
        environment = capture_environment(code_dir)

    run = ActiveRun()
    started_at = datetime.now(UTC)
    start = perf_counter()

    def finish(status: str, error: str | None, result, resources) -> RunRecord:
        record = RunRecord(
            run_id=run.run_id,
            config=snapshot,
            dataset=dataset,
            status=status,
            started_at=started_at.isoformat(),
            finished_at=datetime.now(UTC).isoformat(),
            result=result,
            resources=resources,
            seeds={**run.seeds, "random_seed": seed},
            environment=environment,
            error=error,
            notes=run.notes,
        )
        registry.register(record)
        return record

    def measured() -> dict:
        return {
            "wall_time_seconds": perf_counter() - start,
            "peak_memory_bytes": _peak_memory_bytes(),
            **run.resources,
        }

    try:
        yield run
    except BaseException as exc:  # also record interrupted runs
        try:
            run.record = finish(
                "failed",
                f"{type(exc).__name__}: {exc}",
                run.result,
                ResourceMetrics(**measured()),
            )
        except Exception as recording_error:  # never hide the original failure
            exc.add_note(f"The failed run could not be recorded: {recording_error}")
        raise

    try:
        resources = ResourceMetrics(**measured())
    except TypeError as exc:
        raise RecordValidationError(f"resources: {exc}") from exc

    run.record = finish("completed", None, run.result, resources)
