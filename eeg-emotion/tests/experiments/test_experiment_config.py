import pytest

from eeg_emotion.experiments.configurations import (
    ConfigurationValidationError,
    ExperimentConfig,
)


def valid_config():
    return {
        "schema_version": "1.0",
        "name": "deap_valence_svm",
        "description": "DEAP valence classification",
        "dataset": {
            "name": "deap",
            "parameters": {
                "data_path": "data/deap",
            },
        },
        "preprocessing": [
            {
                "name": "bandpass_filter",
                "parameters": {
                    "low_freq": 4.0,
                    "high_freq": 40.0,
                },
            },
            {
                "name": "segmentation",
                "parameters": {
                    "window_size": 4.0,
                    "overlap": 0.5,
                },
            },
        ],
        "feature_extractor": {
            "name": "psd",
            "parameters": {
                "frequency_bands": [
                    [4, 8],
                    [8, 13],
                    [13, 30],
                    [30, 40],
                ],
            },
        },
        "model": {
            "name": "svm",
            "parameters": {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
            },
        },
        "evaluation": {
            "strategy": "group_k_fold",
            "parameters": {
                "n_splits": 5,
            },
            "group_by": [
                "participant_id",
                "trial_id",
            ],
        },
        "random_seed": 42,
    }


def test_create_valid_configuration():
    config = ExperimentConfig.from_dict(valid_config())

    assert config.name == "deap_valence_svm"
    assert config.dataset.name == "deap"
    assert config.model.name == "svm"
    assert config.random_seed == 42


def test_preprocessing_order_is_preserved():
    config = ExperimentConfig.from_dict(valid_config())

    names = [component.name for component in config.preprocessing]

    assert names == [
        "bandpass_filter",
        "segmentation",
    ]


def test_configuration_to_dict():
    config = ExperimentConfig.from_dict(valid_config())

    result = config.to_dict()

    assert result["dataset"]["name"] == "deap"
    assert result["model"]["parameters"]["kernel"] == "rbf"
    assert result["random_seed"] == 42


def test_configuration_from_dictionary_round_trip():
    original = valid_config()

    config = ExperimentConfig.from_dict(original)
    restored = ExperimentConfig.from_dict(config.to_dict())

    assert restored.to_dict() == config.to_dict()


def test_save_and_load_json(tmp_path):
    config = ExperimentConfig.from_dict(valid_config())

    path = tmp_path / "experiment.json"

    config.to_file(path)

    restored = ExperimentConfig.from_file(path)

    assert restored.to_dict() == config.to_dict()


def test_save_and_load_yaml(tmp_path):
    pytest.importorskip("yaml")

    config = ExperimentConfig.from_dict(valid_config())

    path = tmp_path / "experiment.yaml"

    config.to_file(path)

    restored = ExperimentConfig.from_file(path)

    assert restored.to_dict() == config.to_dict()


def test_missing_required_field():
    data = valid_config()
    del data["dataset"]

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_invalid_random_seed():
    data = valid_config()
    data["random_seed"] = -1

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_boolean_random_seed_is_rejected():
    data = valid_config()
    data["random_seed"] = True

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_invalid_bandpass_configuration():
    data = valid_config()

    data["preprocessing"][0]["parameters"] = {
        "low_freq": 40.0,
        "high_freq": 4.0,
    }

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_invalid_svm_hyperparameters():
    data = valid_config()
    data["model"]["parameters"]["C"] = -1.0

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_grouped_evaluation_requires_group_identifiers():
    data = valid_config()
    data["evaluation"]["group_by"] = []

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_invalid_number_of_folds():
    data = valid_config()
    data["evaluation"]["parameters"]["n_splits"] = 1

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_unsupported_schema_version():
    data = valid_config()
    data["schema_version"] = "99.0"

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_unknown_top_level_field():
    data = valid_config()
    data["unknown_option"] = True

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_custom_component_names_are_supported():
    data = valid_config()

    data["feature_extractor"]["name"] = "custom_feature_extractor"
    data["model"]["name"] = "custom_model"

    config = ExperimentConfig.from_dict(data)

    assert config.feature_extractor.name == "custom_feature_extractor"
    assert config.model.name == "custom_model"


def test_invalid_evaluation_strategy():
    data = valid_config()
    data["evaluation"]["strategy"] = ""

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)


def test_non_finite_parameters_are_rejected():
    data = valid_config()
    data["model"]["parameters"]["C"] = float("nan")

    with pytest.raises(ConfigurationValidationError):
        ExperimentConfig.from_dict(data)
