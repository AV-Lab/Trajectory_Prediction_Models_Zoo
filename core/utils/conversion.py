#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math


def parse_int(value, field_name="value", location=None):
    """Parse a finite integer-valued input or raise a descriptive error.

    Args:
        value: Value to parse.
        field_name (str): Field name included in validation errors.
        location (str or object or None): Optional source location included in
            validation errors, such as a file path and line number.

    Returns:
        int: Parsed integer.

    Raises:
        ValueError: If the input is not finite and integer-valued.
    """
    suffix = "" if location is None else f" in {location}"
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid {field_name}{suffix}: {value!r}."
        ) from exc
    if not math.isfinite(parsed) or not parsed.is_integer():
        raise ValueError(f"{field_name} must be integer-valued{suffix}.")
    return int(parsed)


def parse_float(value, field_name="value", location=None):
    """Parse a finite floating-point input or raise a descriptive error.

    Args:
        value: Value to parse.
        field_name (str): Field name included in validation errors.
        location (str or object or None): Optional source location included in
            validation errors, such as a file path and line number.

    Returns:
        float: Parsed finite value.

    Raises:
        ValueError: If the input cannot be converted or is not finite.
    """
    suffix = "" if location is None else f" in {location}"
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid {field_name}{suffix}: {value!r}."
        ) from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be finite{suffix}.")
    return parsed


def optional_int(value, default=None):
    """
    Convert a value to an integer without raising conversion errors.

    Args:
        value: Value to convert.
        default: Value returned when input is None or conversion fails.

    Returns:
        int or object: Converted integer or `default`.
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def optional_float(value, default=None):
    """
    Convert a value to a float without raising conversion errors.

    Args:
        value: Value to convert.
        default: Value returned when input is None or conversion fails.

    Returns:
        float or object: Converted float or `default`.
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def first_non_null(values):
    """
    Return the first value that is not None.

    Args:
        values (Iterable or None): Values to scan in order.

    Returns:
        object or None: First non-None value, or None when none exists.
    """
    if values is None:
        return None
    for value in values:
        if value is not None:
            return value
    return None
