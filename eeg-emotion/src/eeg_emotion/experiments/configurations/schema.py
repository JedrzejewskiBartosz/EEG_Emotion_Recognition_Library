from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .exceptions import ConfigurationValidationError

SCHEMA_VERSION = "1.0"


def _copy_mapping(value):
    if isinstance(value, Mapping):
        return deepcopy(dict(value))
    return value


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset selection and dataset-specific parameters."""

    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(
            self,
            "parameters",
            _copy_mapping(self.parameters),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "parameters": deepcopy(dict(self.parameters)),
        }


@dataclass(frozen=True)
class ComponentConfig:
    """Generic configuration for a pipeline component."""

    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(
            self,
            "parameters",
            _copy_mapping(self.parameters),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "parameters": deepcopy(dict(self.parameters)),
        }


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration of an experimental evaluation protocol."""

    strategy: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    group_by: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(
            self,
            "parameters",
            _copy_mapping(self.parameters),
        )

        if isinstance(self.group_by, list):
            object.__setattr__(
                self,
                "group_by",
                tuple(self.group_by),
            )

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "parameters": deepcopy(dict(self.parameters)),
            "group_by": list(self.group_by),
        }


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Complete configuration describing a machine-learning experiment.

    The class represents experiment settings only. It does not execute
    dataset loading, preprocessing, feature extraction, training,
    or evaluation.
    """

    name: str
    dataset: DatasetConfig
    feature_extractor: ComponentConfig
    model: ComponentConfig
    evaluation: EvaluationConfig
    random_seed: int

    preprocessing: tuple[ComponentConfig, ...] = ()

    description: str | None = None
    schema_version: str = SCHEMA_VERSION

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.preprocessing, list):
            object.__setattr__(
                self,
                "preprocessing",
                tuple(self.preprocessing),
            )

        object.__setattr__(
            self,
            "metadata",
            _copy_mapping(self.metadata),
        )

        self.validate()

    def validate(self) -> None:
        """Validate the complete experiment configuration."""

        from .validation import validate_experiment_config

        validate_experiment_config(self)

    def to_dict(self) -> dict:
        """Convert the configuration into a serializable dictionary."""

        self.validate()

        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "description": self.description,
            "dataset": self.dataset.to_dict(),
            "preprocessing": [component.to_dict() for component in self.preprocessing],
            "feature_extractor": self.feature_extractor.to_dict(),
            "model": self.model.to_dict(),
            "evaluation": self.evaluation.to_dict(),
            "random_seed": self.random_seed,
            "metadata": deepcopy(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        """Construct an experiment configuration from a dictionary."""

        errors = []

        raw = _expect_mapping(data, "$", errors)

        _check_keys(
            raw,
            {
                "schema_version",
                "name",
                "description",
                "dataset",
                "preprocessing",
                "feature_extractor",
                "model",
                "evaluation",
                "random_seed",
                "metadata",
            },
            "$",
            errors,
        )

        required = {
            "name",
            "dataset",
            "feature_extractor",
            "model",
            "evaluation",
            "random_seed",
        }

        for key in sorted(required - raw.keys()):
            errors.append(f"{key}: required field is missing.")

        name = raw.get("name")

        if not isinstance(name, str) or not name.strip():
            errors.append("name: must be a non-empty string.")
            name = ""

        dataset = _parse_dataset(
            raw.get("dataset"),
            "dataset",
            errors,
        )

        feature_extractor = _parse_component(
            raw.get("feature_extractor"),
            "feature_extractor",
            errors,
        )

        model = _parse_component(
            raw.get("model"),
            "model",
            errors,
        )

        evaluation = _parse_evaluation(
            raw.get("evaluation"),
            "evaluation",
            errors,
        )

        preprocessing_raw = raw.get("preprocessing", [])

        preprocessing = []

        if not isinstance(preprocessing_raw, list | tuple):
            errors.append("preprocessing: expected a list.")
        else:
            for index, component in enumerate(preprocessing_raw):
                preprocessing.append(
                    _parse_component(
                        component,
                        f"preprocessing[{index}]",
                        errors,
                    )
                )

        metadata = raw.get("metadata", {})

        if not isinstance(metadata, Mapping):
            errors.append("metadata: expected a mapping.")
            metadata = {}

        if errors:
            raise ConfigurationValidationError(errors)

        return cls(
            name=name,
            dataset=dataset,
            preprocessing=tuple(preprocessing),
            feature_extractor=feature_extractor,
            model=model,
            evaluation=evaluation,
            random_seed=raw.get("random_seed"),
            description=raw.get("description"),
            schema_version=raw.get(
                "schema_version",
                SCHEMA_VERSION,
            ),
            metadata=metadata,
        )

    @classmethod
    def from_file(cls, path, *, format=None) -> ExperimentConfig:
        """Load a configuration from a YAML or JSON file."""

        from .loader import load_experiment_config

        return load_experiment_config(path, format=format)

    def to_file(self, path, *, format=None) -> None:
        """Save the configuration to a YAML or JSON file."""

        from .loader import save_experiment_config

        save_experiment_config(self, path, format=format)


def _expect_mapping(value, path, errors):
    if not isinstance(value, Mapping):
        errors.append(f"{path}: expected a mapping.")
        return {}

    return dict(value)


def _check_keys(data, allowed, path, errors):
    for key in data:
        if key not in allowed:
            errors.append(f"{path}.{key}: unknown field.")


def _parse_dataset(value, path, errors):
    raw = _expect_mapping(value, path, errors)

    _check_keys(
        raw,
        {"name", "parameters"},
        path,
        errors,
    )

    name = raw.get("name")

    if not isinstance(name, str) or not name.strip():
        errors.append(f"{path}.name: must be a non-empty string.")
        name = ""

    parameters = raw.get("parameters", {})

    if not isinstance(parameters, Mapping):
        errors.append(f"{path}.parameters: expected a mapping.")
        parameters = {}

    return DatasetConfig(
        name=name,
        parameters=parameters,
    )


def _parse_component(value, path, errors):
    raw = _expect_mapping(value, path, errors)

    _check_keys(
        raw,
        {"name", "parameters"},
        path,
        errors,
    )

    name = raw.get("name")

    if not isinstance(name, str) or not name.strip():
        errors.append(f"{path}.name: must be a non-empty string.")
        name = ""

    parameters = raw.get("parameters", {})

    if not isinstance(parameters, Mapping):
        errors.append(f"{path}.parameters: expected a mapping.")
        parameters = {}

    return ComponentConfig(
        name=name,
        parameters=parameters,
    )


def _parse_evaluation(value, path, errors):
    raw = _expect_mapping(value, path, errors)

    _check_keys(
        raw,
        {"strategy", "parameters", "group_by"},
        path,
        errors,
    )

    strategy = raw.get("strategy")

    if not isinstance(strategy, str) or not strategy.strip():
        errors.append(f"{path}.strategy: must be a non-empty string.")
        strategy = ""

    parameters = raw.get("parameters", {})

    if not isinstance(parameters, Mapping):
        errors.append(f"{path}.parameters: expected a mapping.")
        parameters = {}

    group_by = raw.get("group_by", [])

    if not isinstance(group_by, list | tuple):
        errors.append(f"{path}.group_by: expected a list of grouping identifiers.")
        group_by = []

    return EvaluationConfig(
        strategy=strategy,
        parameters=parameters,
        group_by=tuple(group_by),
    )
