import json

import numpy as np
import pytest

from eeg_emotion.experiments.configurations import ExperimentConfig
from eeg_emotion.experiments.tracking import (
    DatasetInfo,
    EvaluationResult,
    ExperimentRegistry,
    FoldResult,
    RecordExistsError,
    RecordNotFoundError,
    RecordValidationError,
    ResourceMetrics,
    RunRecord,
    capture_environment,
    track_run,
)


def make_config(**overrides):
    data = {
        "name": "synthetic_svm",
        "dataset": {"name": "deap", "parameters": {"data_path": "a", "target": "valence"}},
        "feature_extractor": {"name": "psd"},
        "model": {"name": "svm", "parameters": {"C": 1.0}},
        "evaluation": {"strategy": "loso", "group_by": ["participant_id"]},
        "random_seed": 7,
    }
    return ExperimentConfig.from_dict(data | overrides)


def make_result():
    return EvaluationResult(
        level="trial",
        class_labels=["low", "high"],
        label_source="self_report",
        folds=(
            FoldResult(
                "0",
                {"macro_f1": np.float32(0.5), "roc_auc": None},
                train_groups=("s02",),
                test_groups=("s01",),
                confusion_matrix=np.array([[3, 1], [2, 2]]),
            ),
            FoldResult("1", {"macro_f1": 0.7, "roc_auc": 0.6}, ("s01",), ("s02",)),
        ),
    )


LABELS = {"low": "valence < 5", "high": "valence >= 5"}


def make_dataset(**overrides):
    return DatasetInfo("deap", "v1", **({"label_mapping": LABELS} | overrides))


def run_once(registry, config=None, result=None, dataset=None):
    config = config or make_config()

    with track_run(registry, config, dataset or make_dataset(), environment={}) as run:
        run.result = result or make_result()

    return run.record


def test_record_round_trip_through_registry(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    record = run_once(registry)

    loaded = registry.get(record.run_id)

    assert loaded == RunRecord.from_dict(record.to_dict())
    assert loaded.to_dict() == record.to_dict()
    assert loaded.experiment_config().to_dict() == make_config().to_dict()
    assert loaded.seeds == {"random_seed": 7}
    assert loaded.result.folds[0].confusion_matrix == [[3, 1], [2, 2]]


def test_fold_summary_skips_undefined_values():
    summary = make_result().fold_summary()

    assert summary["macro_f1"]["mean"] == pytest.approx(0.6)
    assert summary["roc_auc"] == {"mean": 0.6, "std": None, "n": 1}


def test_stage_timings_accumulate_across_folds(tmp_path):
    registry = ExperimentRegistry(tmp_path)

    with track_run(registry, make_config(), make_dataset(), environment={}) as run:
        for _ in range(2):
            with run.stage("training"):
                pass
        run.resources["n_parameters"] = np.int64(10)
        run.seeds["torch"] = 3
        run.result = make_result()

    assert run.record.resources.training_seconds > 0
    assert run.record.resources.preprocessing_seconds is None
    assert run.record.resources.n_parameters == 10
    assert run.record.seeds == {"random_seed": 7, "torch": 3}


def test_failed_run_is_recorded_and_exception_propagates(tmp_path):
    registry = ExperimentRegistry(tmp_path)

    with (
        pytest.raises(RuntimeError, match="boom"),
        track_run(registry, make_config(), DatasetInfo("deap", "v1"), environment={}),
    ):
        raise RuntimeError("boom")

    (record,) = registry.find(status="failed")
    assert record.error == "RuntimeError: boom"
    assert record.result is None
    assert record.partition_fingerprint() is None


def test_completed_run_without_result_is_rejected(tmp_path):
    registry = ExperimentRegistry(tmp_path)

    with (
        pytest.raises(RecordValidationError, match="result"),
        track_run(registry, make_config(), DatasetInfo("deap", "v1"), environment={}),
    ):
        pass

    assert list(registry) == []


def test_dataset_name_mismatch_fails_before_execution(tmp_path):
    executed = False

    with (
        pytest.raises(RecordValidationError),
        track_run(ExperimentRegistry(tmp_path), make_config(), DatasetInfo("seed", "v1")),
    ):
        executed = True

    assert not executed


def test_registered_record_is_not_overwritten(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    record = run_once(registry)

    with pytest.raises(RecordExistsError):
        registry.register(record)

    assert [path.suffix for path in tmp_path.iterdir()] == [".json"]


@pytest.mark.parametrize("run_id", ["../escape", "", "a/b"])
def test_unsafe_run_ids_are_rejected(tmp_path, run_id):
    with pytest.raises(RecordValidationError):
        ExperimentRegistry(tmp_path).get(run_id)


def test_missing_run(tmp_path):
    with pytest.raises(RecordNotFoundError):
        ExperimentRegistry(tmp_path).get("absent")


def test_damaged_record_is_reported(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    record = run_once(registry)
    path = tmp_path / f"{record.run_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["dataset"]["version"]
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(RecordValidationError, match="version"):
        list(registry)


def test_train_test_overlap_is_rejected():
    with pytest.raises(RecordValidationError, match="both train and test"):
        FoldResult("0", {}, train_groups=("s01",), test_groups=("s01",))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "0.5", True])
def test_invalid_metric_values_are_rejected(value):
    with pytest.raises(RecordValidationError):
        FoldResult("0", {"accuracy": value})


def test_confusion_matrix_must_match_labels():
    with pytest.raises(RecordValidationError):
        EvaluationResult(level="trial", class_labels=["a", "b"], confusion_matrix=[[1]])


def test_negative_resource_is_rejected():
    with pytest.raises(RecordValidationError):
        ResourceMetrics(training_seconds=-1)


def test_fingerprints_separate_configuration_from_partitions(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    base = run_once(registry)
    moved = run_once(
        registry,
        make_config(
            name="renamed",
            dataset={"name": "deap", "parameters": {"data_path": "b", "target": "valence"}},
        ),
    )
    other_model = run_once(registry, make_config(model={"name": "logistic_regression"}))

    assert moved.config_fingerprint() == base.config_fingerprint()
    assert other_model.config_fingerprint() != base.config_fingerprint()
    assert other_model.partition_fingerprint() == base.partition_fingerprint()
    assert len(registry.find(partition_fingerprint=base.partition_fingerprint())) == 3


def test_summary_rows_share_keys_and_filter(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    run_once(registry)
    run_once(
        registry,
        make_config(model={"name": "eegnet"}),
        EvaluationResult(level="window", folds=(FoldResult("0", {"mae": 1.0}),)),
    )

    rows = registry.summary_rows()

    assert rows[0].keys() == rows[1].keys()
    assert [row["model"] for row in registry.summary_rows(model="eegnet")] == ["eegnet"]


def test_environment_outside_git_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    environment = capture_environment(tmp_path)

    assert environment["git_commit"] is None
    assert environment["git_dirty"] is None
    assert "numpy" in environment["packages"]


def test_classification_without_label_mapping_is_rejected(tmp_path):
    registry = ExperimentRegistry(tmp_path)

    with pytest.raises(RecordValidationError, match="label_mapping"):
        run_once(registry, dataset=make_dataset(label_mapping={}))

    assert list(registry) == []


def test_window_metrics_are_stored_beside_trial_metrics(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    result = EvaluationResult(
        level="trial",
        folds=(FoldResult("0", {"mae": 1.0}, window_metrics={"mae": 2.0}),),
    )

    record = run_once(registry, result=result)
    (row,) = registry.summary_rows()

    assert registry.get(record.run_id).result.folds[0].window_metrics == {"mae": 2.0}
    assert (row["mae_mean"], row["window_mae_mean"]) == (1.0, 2.0)


def test_window_metrics_in_window_level_result_are_rejected():
    fold = FoldResult("0", {}, window_metrics={"mae": 1.0})

    with pytest.raises(RecordValidationError, match="window_metrics"):
        EvaluationResult(level="window", folds=(fold,))


def test_summary_rows_report_participant_variability(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    result = EvaluationResult(
        level="trial",
        participant_metrics={"s01": {"mae": 1.0}, "s02": {"mae": 3.0}},
    )

    run_once(registry, result=result)
    (row,) = registry.summary_rows()

    assert row["mae_participant_mean"] == 2.0
    assert row["mae_participant_std"] == pytest.approx(2**0.5)
    assert row["mae_participant_n"] == 2


def test_comparable_runs_need_equal_partitions_seeds_and_labels(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    base = run_once(registry)
    same = run_once(registry, make_config(model={"name": "logistic_regression"}))
    run_once(registry, make_config(random_seed=8))
    run_once(registry, dataset=make_dataset(label_mapping={"low": "x", "high": "y"}))

    assert [r.run_id for r in registry.find_comparable(base.run_id)] == [same.run_id]
