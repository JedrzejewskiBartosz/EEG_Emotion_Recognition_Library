class ExperimentConfigurationError(ValueError):
    """Base exception for experiment configuration errors."""


class ConfigurationFormatError(ExperimentConfigurationError):
    """Raised when a configuration file cannot be parsed or serialized."""


class ConfigurationValidationError(ExperimentConfigurationError):
    """Raised when an experiment configuration fails validation."""

    def __init__(self, errors):
        if isinstance(errors, str):
            errors = [errors]

        self.errors = tuple(errors)

        message = "Invalid experiment configuration:\n"
        message += "\n".join(f"  - {error}" for error in self.errors)

        super().__init__(message)
