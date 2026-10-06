#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Canonical agent categories and dataset-specific XML mapping."""

import xml.etree.ElementTree as ET
from pathlib import Path


UNKNOWN = "unknown"
CANONICAL_CLASSES = (
    "vehicle",
    "pedestrian",
    "cyclist",
    "motorcyclist",
    "other_vru",
    UNKNOWN,
)

_MAPPINGS_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "data" / "datasets" / "mappings"
)
_CATEGORY_MAPPINGS = {}


def to_canonical(raw_class, dataset):
    """Map one dataset-native category to the TrajZoo vocabulary.

    The function loads and validates ``mappings/<dataset>.xml`` on the first
    request for a dataset, then reuses the cached mapping for later objects.
    Native labels are matched exactly and case-sensitively.

    Args:
        raw_class: Exact dataset-native category value.
        dataset: Dataset name matching an XML filename under
            ``core/data/datasets/mappings``.

    Returns:
        Canonical category from ``CANONICAL_CLASSES``.

    Raises:
        FileNotFoundError: If the dataset mapping does not exist.
        ValueError: If the XML is invalid or does not cover ``raw_class``.
    """
    dataset_name = str(dataset).strip().lower()
    if not dataset_name:
        raise ValueError("dataset must be a non-empty category-mapping name.")

    if dataset_name not in _CATEGORY_MAPPINGS:
        mapping_path = _MAPPINGS_DIRECTORY / f"{dataset_name}.xml"
        if not mapping_path.is_file():
            raise FileNotFoundError(
                f"Category mapping file not found: {mapping_path}"
            )

        try:
            root = ET.parse(mapping_path).getroot()
        except ET.ParseError as exc:
            raise ValueError(
                f"Could not parse category mapping XML: {mapping_path}"
            ) from exc

        mapping = {}
        for element in root.findall(".//class"):
            native_category = element.get("raw")
            canonical_category = element.get("canonical")
            if native_category is None or canonical_category is None:
                raise ValueError(
                    f"Every <class> in {mapping_path} must define raw and "
                    "canonical attributes."
                )

            native_category = str(native_category).strip()
            canonical_category = str(canonical_category).strip()
            if not native_category:
                raise ValueError(
                    f"Category mapping {mapping_path} contains an empty raw "
                    "category."
                )
            if canonical_category not in CANONICAL_CLASSES:
                raise ValueError(
                    f"Unsupported canonical category {canonical_category!r} "
                    f"in {mapping_path}. Allowed values: "
                    f"{list(CANONICAL_CLASSES)}."
                )

            previous = mapping.get(native_category)
            if previous is not None and previous != canonical_category:
                raise ValueError(
                    f"Conflicting mappings for native category "
                    f"{native_category!r} in {mapping_path}: {previous!r} and "
                    f"{canonical_category!r}."
                )
            mapping[native_category] = canonical_category

        if not mapping:
            raise ValueError(
                f"Category mapping contains no <class> entries: {mapping_path}"
            )
        _CATEGORY_MAPPINGS[dataset_name] = mapping

    native_category = str(raw_class)
    try:
        return _CATEGORY_MAPPINGS[dataset_name][native_category]
    except KeyError as exc:
        raise ValueError(
            f"Category mapping for {dataset_name!r} does not cover native "
            f"category {native_category!r}."
        ) from exc
