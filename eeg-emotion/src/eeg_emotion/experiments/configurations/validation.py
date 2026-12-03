from collections.abc import Mapping
from math import isfinite

from .exceptions import ConfigurationValidationError
from .schema import (
    SCHEMA_VERSION,
    ComponentConfig,
    DatasetConfig,
    EvaluationConfig,
    ExperimentConfig,
)

GROUPED_STRATEGIES = {
    "group_k_fold",
    "grouped_k_fold",
    "nested_group_k_fold",
    "leave_one_subject_out",
    "loso",
}


def _normalise_name(name):
    if not isinstance(name, str):
        return ""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _is_number(value):
    if isinstance(value, bool):
        return False

    if not isinstance(value, int | float):
        return False

    try:
        return isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _validate_positive_number(value, path, errors, allow_zero=False):
    if not _is_number(value):
        errors.append(f"{path}: expected a finite numeric value.")
        return False

    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        errors.append(f"{path}: must be {qualifier}.")

        return False

    return True


def _validate_positive_integer(value, path, errors, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{path}: expected an integer.")
        return False

    if value < minimum:
        errors.append(f"{path}: must be at least {minimum}.")
        return False

    return True


def _validate_json_value(value, path, errors):
    """Ensure values can be represented in both JSON and YAML."""

    if value is None or isinstance(value, str | bool | int):
        return

    if isinstance(value, float):
        if not isfinite(value):
            errors.append(f"{path}: non-finite numbers are not supported.")
        return

    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                errors.append(f"{path}: mapping keys must be strings.")
                continue

            _validate_json_value(
                item,
                f"{path}.{key}",
                errors,
            )

        return

    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(
                item,
                f"{path}[{index}]",
                errors,
            )

        return

    errors.append(f"{path}: unsupported value type '{type(value).__name__}'.")


def _validate_parameters(parameters, path, errors):
    if not isinstance(parameters, Mapping):
        errors.append(f"{path}: expected a mapping.")
        return

    _validate_json_value(parameters, path, errors)


def _get_parameter(parameters, *names):
    for name in names:
        if name in parameters:
            return parameters[name]

    return None


def _validate_bandpass(parameters, path, errors):
    low = _get_parameter(
        parameters,
        "low_freq",
        "l_freq",
        "fmin",
    )

    high = _get_parameter(
        parameters,
        "high_freq",
        "h_freq",
        "fmax",
    )

    if low is None:
        errors.append(f"{path}.low_freq: required for band-pass filtering.")
    else:
        _validate_positive_number(
            low,
            f"{path}.low_freq",
            errors,
        )

    if high is None:
        errors.append(f"{path}.high_freq: required for band-pass filtering.")
    else:
        _validate_positive_number(
            high,
            f"{path}.high_freq",
            errors,
        )

    if _is_number(low) and _is_number(high) and high <= low:
        errors.append(f"{path}: high frequency must exceed low frequency.")


def _validate_notch(parameters, path, errors):
    frequencies = _get_parameter(
        parameters,
        "frequencies",
        "freqs",
    )

    if frequencies is None:
        frequency = _get_parameter(
            parameters,
            "frequency",
            "freq",
            "notch_freq",
        )

        if frequency is None:
            errors.append(f"{path}: a notch frequency must be specified.")
        else:
            _validate_positive_number(
                frequency,
                f"{path}.frequency",
                errors,
            )

        return

    if not isinstance(frequencies, list) or not frequencies:
        errors.append(f"{path}.frequencies: expected a non-empty list.")
        return

    for index, frequency in enumerate(frequencies):
        _validate_positive_number(
            frequency,
            f"{path}.frequencies[{index}]",
            errors,
        )


def _validate_preprocessing(component, path, errors):
    parameters = component.parameters

    if not isinstance(parameters, Mapping):
        return

    name = _normalise_name(component.name)

    if name in {"bandpass", "bandpass_filter"}:
        _validate_bandpass(parameters, path, errors)

    elif name in {"notch", "notch_filter"}:
        _validate_notch(parameters, path, errors)

    elif name in {"resample", "resampling"}:
        sampling_rate = _get_parameter(
            parameters,
            "target_sfreq",
            "sfreq",
            "sampling_rate",
            "new_sfreq",
        )

        if sampling_rate is None:
            errors.append(f"{path}.parameters: target sampling rate is required.")
        else:
            _validate_positive_number(
                sampling_rate,
                f"{path}.parameters.sampling_rate",
                errors,
            )

    elif name in {"segmentation", "window_segmentation"}:
        window_size = _get_parameter(
            parameters,
            "window_size",
            "window_duration",
            "duration",
        )

        if window_size is None:
            errors.append(f"{path}.parameters.window_size: required.")
        else:
            _validate_positive_number(
                window_size,
                f"{path}.parameters.window_size",
                errors,
            )

        overlap = _get_parameter(
            parameters,
            "overlap",
            "overlap_ratio",
        )

        if overlap is not None and (not _is_number(overlap) or not 0 <= overlap < 1):
            errors.append(f"{path}.parameters.overlap: must be in [0, 1).")

    elif name in {"channel_selection", "select_channels"}:
        channels = _get_parameter(
            parameters,
            "channels",
            "channel_names",
            "picks",
        )

        if not isinstance(channels, list) or not channels:
            errors.append(f"{path}.parameters.channels: expected a non-empty list.")
        elif any(
            not (
                isinstance(channel, str)
                and channel.strip()
                or isinstance(channel, int)
                and not isinstance(channel, bool)
                and channel >= 0
            )
            for channel in channels
        ):
            errors.append(
                f"{path}.parameters.channels: "
                "entries must be non-empty names or non-negative indices."
            )


def _validate_feature_extractor(component, path, errors):
    parameters = component.parameters

    if not isinstance(parameters, Mapping):
        return

    name = _normalise_name(component.name)

    if name in {
        "psd",
        "power_spectral_density",
        "frequency_band_power",
        "band_power",
        "differential_entropy",
    }:
        bands = _get_parameter(
            parameters,
            "frequency_bands",
            "bands",
        )

        if bands is not None:
            if not isinstance(bands, list) or not bands:
                errors.append(f"{path}.parameters.frequency_bands: expected a non-empty list.")
            else:
                for index, band in enumerate(bands):
                    band_path = f"{path}.parameters.frequency_bands[{index}]"

                    if not isinstance(band, list) or len(band) != 2:
                        errors.append(f"{band_path}: expected [low, high].")
                        continue

                    low, high = band

                    low_valid = _validate_positive_number(
                        low,
                        f"{band_path}[0]",
                        errors,
                        allow_zero=True,
                    )

                    high_valid = _validate_positive_number(
                        high,
                        f"{band_path}[1]",
                        errors,
                    )

                    if low_valid and high_valid and high <= low:
                        errors.append(f"{band_path}: upper frequency must exceed lower frequency.")

    if "n_fft" in parameters:
        _validate_positive_integer(
            parameters["n_fft"],
            f"{path}.parameters.n_fft",
            errors,
        )


def _validate_model(component, path, errors):
    parameters = component.parameters

    if not isinstance(parameters, Mapping):
        return

    name = _normalise_name(component.name)

    if name in {
        "svm",
        "svc",
        "linear_svm",
        "rbf_svm",
        "svr",
        "support_vector_regression",
    }:
        if "C" in parameters:
            _validate_positive_number(
                parameters["C"],
                f"{path}.parameters.C",
                errors,
            )

        if "gamma" in parameters:
            gamma = parameters["gamma"]

            if isinstance(gamma, str):
                if gamma not in {"scale", "auto"}:
                    errors.append(
                        f"{path}.parameters.gamma: expected a positive number, 'scale', or 'auto'."
                    )
            else:
                _validate_positive_number(
                    gamma,
                    f"{path}.parameters.gamma",
                    errors,
                )

        if "kernel" in parameters:
            kernel = parameters["kernel"]

            if not isinstance(kernel, str) or kernel not in {
                "linear",
                "rbf",
                "poly",
                "sigmoid",
                "precomputed",
            }:
                errors.append(f"{path}.parameters.kernel: unsupported SVM kernel.")

        if "degree" in parameters:
            _validate_positive_integer(
                parameters["degree"],
                f"{path}.parameters.degree",
                errors,
            )

    elif name in {"logistic_regression", "logistic"}:
        if "C" in parameters:
            _validate_positive_number(
                parameters["C"],
                f"{path}.parameters.C",
                errors,
            )

        if "max_iter" in parameters:
            _validate_positive_integer(
                parameters["max_iter"],
                f"{path}.parameters.max_iter",
                errors,
            )

    elif name == "eegnet":
        dropout = _get_parameter(
            parameters,
            "dropout",
            "dropout_rate",
        )

        if dropout is not None and (not _is_number(dropout) or not 0 <= dropout < 1):
            errors.append(f"{path}.parameters.dropout: must be in [0, 1).")
        for parameter in (
            "n_channels",
            "n_times",
            "n_classes",
            "F1",
            "D",
            "F2",
        ):
            if parameter in parameters:
                minimum = 2 if parameter == "n_classes" else 1

                _validate_positive_integer(
                    parameters[parameter],
                    f"{path}.parameters.{parameter}",
                    errors,
                    minimum=minimum,
                )

    for parameter in ("learning_rate", "lr"):
        if parameter in parameters:
            _validate_positive_number(
                parameters[parameter],
                f"{path}.parameters.{parameter}",
                errors,
            )

    if "weight_decay" in parameters:
        _validate_positive_number(
            parameters["weight_decay"],
            f"{path}.parameters.weight_decay",
            errors,
            allow_zero=True,
        )


def _validate_component(component, path, errors):
    if not isinstance(component, ComponentConfig):
        errors.append(f"{path}: expected a ComponentConfig.")
        return

    if not isinstance(component.name, str) or not component.name.strip():
        errors.append(f"{path}.name: must be a non-empty string.")

    _validate_parameters(
        component.parameters,
        f"{path}.parameters",
        errors,
    )


def _validate_evaluation(config, errors):
    evaluation = config.evaluation

    if not isinstance(evaluation, EvaluationConfig):
        errors.append("evaluation: expected an EvaluationConfig.")
        return

    if not isinstance(evaluation.strategy, str) or not evaluation.strategy.strip():
        errors.append("evaluation.strategy: must be a non-empty string.")

    _validate_parameters(
        evaluation.parameters,
        "evaluation.parameters",
        errors,
    )

    if not isinstance(evaluation.group_by, list | tuple):
        errors.append("evaluation.group_by: expected a list.")
        return

    for index, identifier in enumerate(evaluation.group_by):
        if not isinstance(identifier, str) or not identifier.strip():
            errors.append(f"evaluation.group_by[{index}]: must be a non-empty string.")

    strategy = _normalise_name(evaluation.strategy) if isinstance(evaluation.strategy, str) else ""

    if strategy in GROUPED_STRATEGIES and not evaluation.group_by:
        errors.append(f"evaluation.group_by: required for '{strategy}'.")

    parameters = evaluation.parameters

    if not isinstance(parameters, Mapping):
        return

    for parameter in ("n_splits", "inner_splits", "outer_splits"):
        if parameter in parameters:
            _validate_positive_integer(
                parameters[parameter],
                f"evaluation.parameters.{parameter}",
                errors,
                minimum=2,
            )

    for parameter in ("test_size", "validation_size", "val_size"):
        if parameter in parameters:
            value = parameters[parameter]

            if not _is_number(value) or not 0 < value < 1:
                errors.append(f"evaluation.parameters.{parameter}: must be between 0 and 1.")

    if "train_size" in parameters:
        value = parameters["train_size"]

        if not _is_number(value) or not 0 < value <= 1:
            errors.append("evaluation.parameters.train_size: must be in (0, 1].")

    if "shuffle" in parameters and not isinstance(parameters["shuffle"], bool):
        errors.append("evaluation.parameters.shuffle: expected a boolean.")
    if "random_state" in parameters:
        _validate_positive_integer(
            parameters["random_state"],
            "evaluation.parameters.random_state",
            errors,
            minimum=0,
        )


def validate_experiment_config(config: ExperimentConfig) -> None:
    """Validate all experiment configuration sections."""

    errors = []

    if not isinstance(config, ExperimentConfig):
        raise ConfigurationValidationError("Expected an ExperimentConfig instance.")

    if not isinstance(config.name, str) or not config.name.strip():
        errors.append("name: must be a non-empty string.")

    if config.schema_version != SCHEMA_VERSION:
        errors.append(
            f"schema_version: unsupported version "
            f"'{config.schema_version}'. Expected '{SCHEMA_VERSION}'."
        )

    if config.description is not None and not isinstance(config.description, str):
        errors.append("description: expected a string or null.")

    if not isinstance(config.dataset, DatasetConfig):
        errors.append("dataset: expected a DatasetConfig.")
    else:
        if not isinstance(config.dataset.name, str) or not config.dataset.name.strip():
            errors.append("dataset.name: must be a non-empty string.")

        _validate_parameters(
            config.dataset.parameters,
            "dataset.parameters",
            errors,
        )

    if not isinstance(config.preprocessing, list | tuple):
        errors.append("preprocessing: expected a list or tuple.")
    else:
        for index, component in enumerate(config.preprocessing):
            path = f"preprocessing[{index}]"

            _validate_component(component, path, errors)

            if isinstance(component, ComponentConfig):
                _validate_preprocessing(
                    component,
                    f"{path}.parameters",
                    errors,
                )

    _validate_component(
        config.feature_extractor,
        "feature_extractor",
        errors,
    )

    if isinstance(config.feature_extractor, ComponentConfig):
        _validate_feature_extractor(
            config.feature_extractor,
            "feature_extractor",
            errors,
        )

    _validate_component(
        config.model,
        "model",
        errors,
    )

    if isinstance(config.model, ComponentConfig):
        _validate_model(
            config.model,
            "model",
            errors,
        )

    _validate_evaluation(config, errors)

    if (
        isinstance(config.random_seed, bool)
        or not isinstance(config.random_seed, int)
        or config.random_seed < 0
    ):
        errors.append("random_seed: must be a non-negative integer.")

    _validate_parameters(
        config.metadata,
        "metadata",
        errors,
    )

    if errors:
        raise ConfigurationValidationError(errors)
