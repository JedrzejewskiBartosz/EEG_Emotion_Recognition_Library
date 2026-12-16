# Experiment Tracking and Result Registry

`eeg_emotion.experiments.tracking` records what was run, on which data, in which
environment, and what came out. It builds on the
[experiment configuration system](experiments.md).

## Recording a run

```python
from eeg_emotion.experiments.configurations import ExperimentConfig
from eeg_emotion.experiments.tracking import (
    DatasetInfo,
    EvaluationResult,
    ExperimentRegistry,
    FoldResult,
    track_run,
)

config = ExperimentConfig.from_file("examples/configurations/deap_valence_svm.yaml")
registry = ExperimentRegistry("runs/registry")
dataset = DatasetInfo(
    name="deap",
    version="data_preprocessed_python",
    label_mapping={"low": "valence < 5", "high": "valence >= 5"},
)

with track_run(registry, config, dataset) as run:
    with run.stage("training"):
        ...  # seed generators from config.random_seed, then fit and evaluate

    # Placeholder values: use the output of your evaluation code.
    run.result = EvaluationResult(
        level="trial",
        class_labels=["low", "high"],
        label_source="self_report",
        folds=(
            FoldResult(
                fold_id="0",
                metrics={"balanced_accuracy": 0.5, "macro_f1": 0.5},
                train_groups=("s02", "s03"),
                test_groups=("s01",),
                confusion_matrix=[[10, 10], [10, 10]],
            ),
        ),
    )

print(run.record.run_id)
```

## What a record contains

| Field | Content |
|---|---|
| `config` | Full configuration: dataset selection, preprocessing, features, model, evaluation protocol, seed. |
| `dataset` | Dataset name, version, label mapping, optional checksum and details. |
| `seeds` | `random_seed` plus any others reported through `run.seeds`. |
| `environment` | Python, platform, package versions, git commit and whether the tree was dirty. |
| `started_at`, `finished_at` | UTC timestamps in ISO 8601 format. |
| `resources` | Wall and stage times, peak memory, and optionally latency and model size. |
| `result` | Evaluation level, label source, per-fold metrics, partitions, hyperparameters and confusion matrices, participant-level and pooled metrics. |
| `status`, `error` | `completed`, or `failed` with the exception message. |

Set `prediction_latency_seconds`, `n_parameters`, `feature_dimensions` or `extra`
through `run.resources["..."]`.

## Querying and reproducing

```python
runs = registry.find(dataset="deap", model="svm", status="completed")
record = runs[-1]

config = record.experiment_config()  # run it again
rows = registry.summary_rows(dataset="deap")  # flat table of fold means and stds
comparable = registry.find_comparable(record.run_id)  # same partitions and seeds
```

- `config_fingerprint()` is equal for runs with the same result-affecting settings.
  Name, description, metadata and `data_path` are ignored.
- `partition_fingerprint()` is equal for runs scored on the same data, labels and
  outer folds. It is `None` if the folds do not list their test groups.

## Reporting levels and variability

- Report trial-level results as `level="trial"`. Window-level diagnostics of the
  same run go in `FoldResult.window_metrics`.
- Fill `participant_metrics` to get variability across participants from
  `participant_summary()` and `summary_rows()`. It is not enforced.
- Classification runs (with `class_labels`) need `DatasetInfo.label_mapping`;
  without it the run is not stored.

## Guarantees and limits

- Records are never overwritten. Each is one JSON file; the registry directory
  must be on a filesystem that supports hard links.
- Undefined metrics are stored as `null`; NaN and infinity are rejected.
- A fold with the same group in train and test is rejected. This checks only the
  identifiers given: it does not replace leakage checks in the evaluation code.
- Seeds are recorded, not applied. Exact numerical reproduction can still depend
  on hardware and on nondeterministic operations.
- A run with a dirty git tree cannot be rebuilt from its commit alone.
- `peak_memory_bytes` is the peak of the whole process, excludes GPU memory, and
  is unavailable on Windows.
- A process killed outright leaves no record.
- Records include group identifiers, `data_path` and error messages. Check them
  against dataset licences before sharing.
