#!/usr/bin/env python3
"""Convert user-facing trajectory lengths into point counts."""

import math


def resolve_sequence_length(value, sample_fps, name="sequence_length"):
    """Resolve a positive point count or duration to integer points.

    Args:
        value (int or str): Integer point count, integer string, or duration
            ending in `s`, such as `"3.2s"`.
        sample_fps (float or None): Frequency used to convert durations.
        name (str): Parameter name used in validation errors.

    Returns:
        int: Positive number of trajectory points.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or duration string.")

    if isinstance(value, int):
        points = value
    elif isinstance(value, str):
        normalized = value.strip().lower()
        if normalized.endswith("s"):
            if sample_fps is None:
                raise ValueError(
                    f"{name} uses seconds, so sample_fps must be specified."
                )
            try:
                seconds = float(normalized[:-1].strip())
            except ValueError as error:
                raise ValueError(
                    f"{name} must be an integer or a duration such as '3.2s'."
                ) from error
            if not math.isfinite(seconds) or seconds <= 0.0:
                raise ValueError(f"{name} duration must be positive and finite.")
            exact_points = seconds * float(sample_fps)
            points = int(round(exact_points))
            if not math.isclose(exact_points, points, abs_tol=1e-9):
                raise ValueError(
                    f"{name}={value!r} at sample_fps={sample_fps} produces "
                    f"{exact_points:g} points; the result must be an integer."
                )
        else:
            try:
                points = int(normalized)
            except ValueError as error:
                raise ValueError(
                    f"{name} must be an integer or a duration such as '3.2s'."
                ) from error
            if str(points) != normalized and normalized != f"+{points}":
                raise ValueError(
                    f"{name} must be an integer or a duration such as '3.2s'."
                )
    else:
        raise TypeError(f"{name} must be an integer or duration string.")

    if points <= 0:
        raise ValueError(f"{name} must resolve to a positive number of points.")
    return points


def resolve_minimum_sequence_length(
    value,
    sample_fps,
    name="minimum_sequence_length",
):
    """Resolve `-1` or a positive minimum expressed in points or seconds."""
    if value == -1 or (isinstance(value, str) and value.strip() == "-1"):
        return -1
    return resolve_sequence_length(value, sample_fps, name)
