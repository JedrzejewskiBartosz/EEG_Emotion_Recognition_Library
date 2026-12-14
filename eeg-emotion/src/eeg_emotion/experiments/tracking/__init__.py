"""Recording of experiment definitions, execution metadata and results."""

from .environment import capture_environment
from .exceptions import (
    RecordExistsError,
    RecordNotFoundError,
    RecordValidationError,
    RegistryError,
)
from .recorder import ActiveRun, track_run
from .records import (
    RECORD_SCHEMA_VERSION,
    DatasetInfo,
    EvaluationResult,
    FoldResult,
    ResourceMetrics,
    RunRecord,
)
from .registry import ExperimentRegistry

__all__ = [
    "RECORD_SCHEMA_VERSION",
    "ActiveRun",
    "DatasetInfo",
    "EvaluationResult",
    "ExperimentRegistry",
    "FoldResult",
    "RecordExistsError",
    "RecordNotFoundError",
    "RecordValidationError",
    "RegistryError",
    "ResourceMetrics",
    "RunRecord",
    "capture_environment",
    "track_run",
]
