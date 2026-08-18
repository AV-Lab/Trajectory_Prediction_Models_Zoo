#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

try:
    import imageio.v3 as iio
except ImportError:
    iio = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image_file(path):
    """
    Load one image file in its native channel representation.

    Args:
        path (str or Path): Image file path.

    Returns:
        np.ndarray: Loaded image array.

    Raises:
        FileNotFoundError: If the path does not identify a file.
        ValueError: If the file extension is unsupported.
        ImportError: If imageio is unavailable.
    """
    path = _require_image_path(path)
    suffix = path.suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        valid = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise ValueError(
            f"Unsupported image format {suffix!r} for {path}. Supported: {valid}."
        )
    if iio is None:
        raise ImportError("imageio is required to load image sensor data.")
    return iio.imread(path)


def _require_image_path(path):
    """
    Resolve an image path and require it to identify an existing file.

    Args:
        path (str or Path): Image file path.

    Returns:
        Path: Expanded existing image path.

    Raises:
        FileNotFoundError: If the path does not identify a file.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"image sensor file does not exist: {path}")
    return path
