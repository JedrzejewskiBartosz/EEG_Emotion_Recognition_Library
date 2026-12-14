class RegistryError(ValueError):
    """Base exception for experiment tracking errors."""


class RecordValidationError(RegistryError):
    """Raised when a run record or one of its parts is invalid."""


class RecordExistsError(RegistryError):
    """Raised when registering a run ID that is already stored."""


class RecordNotFoundError(RegistryError):
    """Raised when a requested run ID is not in the registry."""
