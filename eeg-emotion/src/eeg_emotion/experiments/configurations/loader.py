import json
from pathlib import Path

from .exceptions import ConfigurationFormatError
from .schema import ExperimentConfig


def _resolve_format(path, requested_format=None):
    value = path.suffix if requested_format is None else requested_format

    file_format = str(value).lower().lstrip(".")

    if file_format == "yml":
        file_format = "yaml"

    if file_format not in {"yaml", "json"}:
        raise ConfigurationFormatError(
            f"Unsupported configuration format: {file_format!r}. "
            "Supported formats are YAML and JSON."
        )

    return file_format


def load_experiment_config(path, *, format=None):
    """
    Load an experiment configuration from YAML or JSON.

    Parameters
    ----------
    path:
        Configuration file path.
    format:
        Optional explicit format. Otherwise inferred from the extension.

    Returns
    -------
    ExperimentConfig
        Validated experiment configuration.
    """

    path = Path(path)
    file_format = _resolve_format(path, format)

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationFormatError(
            f"Could not read configuration file '{path}': {exc}"
        ) from exc

    if file_format == "json":
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ConfigurationFormatError(
                f"Invalid JSON in '{path}', line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc

    else:
        try:
            import yaml
        except ImportError as exc:
            raise ConfigurationFormatError(
                "YAML support requires PyYAML. Install it using: pip install PyYAML"
            ) from exc

        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ConfigurationFormatError(f"Invalid YAML in '{path}': {exc}") from exc

    return ExperimentConfig.from_dict(data)


def save_experiment_config(
    config: ExperimentConfig,
    path,
    *,
    format=None,
):
    """
    Serialize an experiment configuration into YAML or JSON.

    The destination directory must already exist.
    """

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig instance.")

    config.validate()

    path = Path(path)
    file_format = _resolve_format(path, format)

    data = config.to_dict()

    if file_format == "json":
        content = json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    else:
        try:
            import yaml
        except ImportError as exc:
            raise ConfigurationFormatError(
                "YAML support requires PyYAML. Install it using: pip install PyYAML"
            ) from exc

        try:
            content = yaml.safe_dump(
                data,
                sort_keys=False,
                allow_unicode=True,
            )
        except yaml.YAMLError as exc:
            raise ConfigurationFormatError(
                f"Could not serialize YAML configuration: {exc}"
            ) from exc

    try:
        path.write_text(content + "\n", encoding="utf-8")
    except OSError as exc:
        raise ConfigurationFormatError(f"Could not save configuration to '{path}': {exc}") from exc
