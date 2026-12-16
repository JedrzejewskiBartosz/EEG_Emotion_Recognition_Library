"""Conversion of record values to strict, portable JSON types."""

from collections.abc import Mapping
from math import isfinite
from typing import Any

from .exceptions import RecordValidationError


def to_json_value(value: Any, path: str) -> Any:
    """
    Return a deep, JSON-compatible copy of ``value``.

    NumPy scalars and arrays are converted to built-in types and tuples to
    lists. NaN and infinity are rejected: use ``None`` for undefined values.
    """

    # NumPy scalars and arrays both expose ``tolist``.
    if hasattr(value, "tolist"):
        value = value.tolist()

    if value is None or isinstance(value, str | bool | int):
        return value

    if isinstance(value, float):
        if not isfinite(value):
            raise RecordValidationError(f"{path}: non-finite number; use None if undefined.")
        return float(value)

    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise RecordValidationError(f"{path}: mapping keys must be strings.")
        return {key: to_json_value(item, f"{path}.{key}") for key, item in value.items()}

    if isinstance(value, list | tuple):
        return [to_json_value(item, f"{path}[{index}]") for index, item in enumerate(value)]

    raise RecordValidationError(f"{path}: unsupported value type '{type(value).__name__}'.")
