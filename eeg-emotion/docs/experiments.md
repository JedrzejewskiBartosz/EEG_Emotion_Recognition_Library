# Experiment Configuration

## Overview

The experiment configuration system provides a unified interface for defining and managing machine-learning experiments without modifying implementation code.

An experiment configuration describes the complete experimental setup, including:

- Dataset selection and dataset-specific parameters.
- Preprocessing operations and their execution order.
- Feature extraction methods and parameters.
- Model selection and hyperparameters.
- Evaluation strategy and split parameters.
- Random seed.
- Experiment metadata.

Configurations are represented using structured Python objects and can be loaded from or saved to YAML and JSON files.

Every configuration is validated during construction or loading.

## Configuration Structure

An experiment configuration consists of the following sections:

| Section | Description |
|---|---|
| `schema_version` | Configuration schema version. |
| `name` | Unique experiment name. |
| `description` | Optional experiment description. |
| `dataset` | Dataset identifier and parameters. |
| `preprocessing` | Ordered list of preprocessing operations. |
| `feature_extractor` | Feature extraction method and parameters. |
| `model` | Model identifier and hyperparameters. |
| `evaluation` | Evaluation strategy and split configuration. |
| `random_seed` | Random seed for reproducibility. |
| `metadata` | Optional additional experiment metadata. |

Each configurable component uses a common structure:

- `name`: Component identifier.
- `parameters`: Dictionary containing component-specific parameters.

This structure allows new datasets, preprocessing operations, feature extractors, and models to be introduced without changing the general configuration schema.

## Loading a Configuration

Load an existing YAML or JSON configuration using `ExperimentConfig.from_file()`.

```python
from eeg_emotion.experiments.configurations import ExperimentConfig

config = ExperimentConfig.from_file(
    "examples/configurations/deap_valence_svm.yaml"
)
```

The file format is automatically detected from its extension.

## Accessing Configuration Parameters

Individual experiment settings can be accessed through their corresponding attributes.

```python
print(config.name)

print(config.dataset.name)
print(config.dataset.parameters)

print(config.feature_extractor.name)
print(config.feature_extractor.parameters)

print(config.model.name)
print(config.model.parameters)

print(config.evaluation.strategy)
print(config.evaluation.group_by)

print(config.random_seed)
```

Preprocessing operations are stored in their defined execution order.

```python
for operation in config.preprocessing:
    print(operation.name)
    print(operation.parameters)
```

## Creating a Configuration Programmatically

Configurations can also be constructed from Python dictionaries using `ExperimentConfig.from_dict()`.

```python
from eeg_emotion.experiments.configurations import ExperimentConfig

config = ExperimentConfig.from_dict({
    "schema_version": "1.0",

    "name": "custom_experiment",

    "description": "Custom EEG emotion recognition experiment",

    "dataset": {
        "name": "deap",
        "parameters": {
            "data_path": "data/deap"
        }
    },

    "preprocessing": [],

    "feature_extractor": {
        "name": "psd",
        "parameters": {}
    },

    "model": {
        "name": "svm",
        "parameters": {
            "kernel": "rbf",
            "C": 1.0
        }
    },

    "evaluation": {
        "strategy": "group_k_fold",
        "parameters": {
            "n_splits": 5
        },
        "group_by": [
            "participant_id",
            "trial_id"
        ]
    },

    "random_seed": 42,

    "metadata": {
        "research_stage": "baseline"
    }
})
```

## Saving Configurations

Use `ExperimentConfig.to_file()` to serialize an experiment configuration.

The output format is determined by the file extension.

```python
# Save as JSON
config.to_file("experiment.json")

# Save as YAML
config.to_file("experiment.yaml")
```

The complete configuration structure is preserved during serialization.

## Working with JSON and YAML

Both supported formats provide equivalent configuration functionality.

### YAML example

```yaml
schema_version: "1.0"

name: "deap_valence_svm"

dataset:
  name: "deap"
  parameters:
    data_path: "data/deap"

preprocessing:
  - name: "bandpass_filter"
    parameters:
      low_freq: 4.0
      high_freq: 40.0

feature_extractor:
  name: "psd"
  parameters:
    frequency_bands:
      - [4, 8]
      - [8, 13]
      - [13, 30]
      - [30, 40]

model:
  name: "svm"
  parameters:
    kernel: "rbf"
    C: 1.0
    gamma: "scale"

evaluation:
  strategy: "group_k_fold"
  parameters:
    n_splits: 5
  group_by:
    - "participant_id"
    - "trial_id"

random_seed: 42
```

### JSON example

```json
{
  "schema_version": "1.0",
  "name": "deap_valence_svm",
  "dataset": {
    "name": "deap",
    "parameters": {
      "data_path": "data/deap"
    }
  },
  "preprocessing": [
    {
      "name": "bandpass_filter",
      "parameters": {
        "low_freq": 4.0,
        "high_freq": 40.0
      }
    }
  ],
  "feature_extractor": {
    "name": "psd",
    "parameters": {}
  },
  "model": {
    "name": "svm",
    "parameters": {
      "kernel": "rbf",
      "C": 1.0
    }
  },
  "evaluation": {
    "strategy": "group_k_fold",
    "parameters": {
      "n_splits": 5
    },
    "group_by": [
      "participant_id",
      "trial_id"
    ]
  },
  "random_seed": 42
}
```

## Configuration Validation

Experiment configurations are validated automatically when constructed or loaded.

Validation covers:

- Required configuration sections.
- Configuration schema version.
- Component identifiers.
- Parameter types and supported value structures.
- Preprocessing parameters.
- Feature extraction parameters.
- Known model hyperparameters.
- Evaluation settings.
- Participant and trial grouping identifiers.
- Random seed values.
- Serialization-compatible parameter values.

Invalid configurations raise `ConfigurationValidationError`, which provides information about the fields that failed validation.

Example:

```python
from eeg_emotion.experiments.configurations import (
    ExperimentConfig,
    ConfigurationValidationError,
)

try:
    config = ExperimentConfig.from_file(
        "experiment.yaml"
    )

except ConfigurationValidationError as error:
    print(error)
```

Component-specific validation is applied to recognized component identifiers. Unknown component identifiers are permitted to maintain extensibility, but their implementation-specific parameters must be validated by the corresponding components when those are introduced.

## Evaluation Configuration and Data Leakage

The evaluation section allows researchers to describe different experimental evaluation protocols.

Supported configuration strategies include:

- Grouped K-fold cross-validation.
- Leave-One-Subject-Out evaluation.
- Nested grouped cross-validation.
- Subject-dependent evaluation.
- Cross-session evaluation.
- Stimulus-independent evaluation.
- Cross-context evaluation.
- Cross-dataset evaluation.

The `group_by` field specifies the identifiers that should be used to organize evaluation partitions.

For example:

```yaml
evaluation:
  strategy: "group_k_fold"

  parameters:
    n_splits: 5
    shuffle: true

  group_by:
    - "participant_id"
    - "trial_id"
```

These fields describe the intended evaluation protocol. Actual partition generation and leakage prevention are responsibilities of the evaluation module, not the configuration system.

## Reproducibility

Every experiment configuration includes an explicit `random_seed` parameter.

```yaml
random_seed: 42
```

The seed is preserved when configurations are loaded, serialized, and reconstructed.

Subsequent experiment execution components are responsible for applying the configured seed to the relevant random number generators.

Configurations can therefore serve as persistent records of the settings used in individual experiments.

## Error Handling

The configuration package exposes the following exceptions:

| Exception | Description |
|---|---|
| `ExperimentConfigurationError` | Base exception for configuration-related errors. |
| `ConfigurationValidationError` | Raised when configuration validation fails. |
| `ConfigurationFormatError` | Raised when loading or serialization fails. |

Example:

```python
from eeg_emotion.experiments.configurations import (
    ConfigurationFormatError,
    ConfigurationValidationError,
)

try:
    config = ExperimentConfig.from_file(
        "experiment.yaml"
    )

except ConfigurationValidationError as error:
    print(f"Configuration validation failed: {error}")

except ConfigurationFormatError as error:
    print(f"Configuration file error: {error}")
```

## Extensibility

The configuration schema is designed to accommodate additional components without requiring modifications to the general experiment configuration structure.

For example, a new feature extractor can be introduced by specifying its identifier and parameters:

```yaml
feature_extractor:
  name: "tucker_decomposition"
  parameters:
    rank: [5, 5, 5]
    init: "svd"
```

Similarly, new model architectures and dataset adapters can provide their own configuration parameters.

Component identifiers and their parameters are interpreted by the corresponding implementation modules.

The configuration package is responsible for representing, validating, loading, and saving these definitions.

## Dependencies

YAML support requires PyYAML.

Install it using:

```bash
pip install PyYAML
```

JSON support uses Python's standard library and does not require additional dependencies.

## Scope and Responsibilities

The experiment configuration system is responsible for:

- Defining experiment configurations.
- Validating configuration structures.
- Loading YAML and JSON files.
- Saving YAML and JSON files.
- Preserving experiment parameters.
- Providing a reusable public Python interface.

The following responsibilities belong to other project modules:

- Dataset loading and adaptation.
- EEG preprocessing execution.
- Feature extraction execution.
- Model initialization and training.
- Evaluation split generation.
- Hyperparameter optimization.
- Experiment result tracking and comparison (see [experiment_tracking.md](experiment_tracking.md)).

This separation ensures that experiment definitions remain independent of their execution and can be reused by subsequent training, evaluation, and benchmarking components.
