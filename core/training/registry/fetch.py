#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read-only lookups against YAML-declared component specs.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .spec import ComponentSpec


SPEC_ROOT = Path(__file__).resolve().parent / "specs"


@dataclass
class _SpecRegistry:
    specs_by_key: dict = field(default_factory=dict)
    aliases_by_key: dict = field(default_factory=dict)


def _spec_key(component_type, name):
    return str(component_type).lower(), str(name).lower()


def _add_spec(registry, spec):
    if not isinstance(spec, ComponentSpec):
        raise TypeError("_add_spec expects a ComponentSpec.")

    key = _spec_key(spec.component_type, spec.name)
    if key in registry.specs_by_key:
        raise ValueError(f"Component already declared: {spec.component_type}/{spec.name}")

    registry.specs_by_key[key] = spec
    for name in spec.names:
        alias_key = _spec_key(spec.component_type, name)
        if alias_key in registry.aliases_by_key:
            raise ValueError(f"Component alias already declared: {spec.component_type}/{name}")
        registry.aliases_by_key[alias_key] = key

    return spec


def _load_spec(path):
    path = Path(path)
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    return ComponentSpec.from_dict(data, spec_path=str(path))


@lru_cache(maxsize=1)
def _load_registry():
    registry = _SpecRegistry()
    for path in sorted(SPEC_ROOT.rglob("*.yaml")):
        _add_spec(registry, _load_spec(path))
    return registry


def fetch_component(component_type, name, registry=None):
    """
    Look up a registered component spec by name or alias.

    Args:
        component_type (str): Registry namespace, e.g. "model", "dataset".
        name (str): Canonical name or alias of the component.
        registry (object or None): Registry to search. Defaults to
            the process-wide default registry.

    Returns:
        ComponentSpec: The matching spec.

    Raises:
        ValueError: If no component is registered under `component_type`/`name`.
    """
    registry = registry or _load_registry()
    alias_key = _spec_key(component_type, name)
    key = registry.aliases_by_key.get(alias_key)
    if key is None:
        valid = ", ".join(list_component_names(component_type, registry=registry))
        raise ValueError(
            f"Unknown {component_type}: {name}. "
            f"Expected one of: {valid or 'none registered'}."
        )
    return registry.specs_by_key[key]


def list_component_names(component_type=None, include_aliases=True, registry=None):
    """
    List the names of registered components, e.g. for CLI `choices=`.

    Args:
        component_type (str or None): Restrict to this registry namespace,
            or None to list across all namespaces.
        include_aliases (bool): If True, include alias names alongside
            canonical names.
        registry (object or None): Registry to search. Defaults to
            the process-wide default registry.

    Returns:
        list[str]: Sorted, de-duplicated component (and alias) names.
    """
    registry = registry or _load_registry()
    specs = list_component_specs(component_type=component_type, registry=registry)

    names = []
    for spec in specs:
        names.append(spec.name)
        if include_aliases:
            names.extend(spec.aliases)
    return sorted(set(names))


def list_component_types(registry=None):
    """
    List every component type declared by the loaded YAML specs.

    Args:
        registry (object or None): Registry to search. Defaults to the
            process-wide default registry.

    Returns:
        list[str]: Sorted component type names.
    """
    registry = registry or _load_registry()
    return sorted({spec.component_type for spec in registry.specs_by_key.values()})


def list_component_specs(component_type=None, registry=None):
    """
    List registered component specs.

    Args:
        component_type (str or None): Restrict to this registry namespace,
            or None to list across all namespaces.
        registry (object or None): Registry to search. Defaults to
            the process-wide default registry.

    Returns:
        list[ComponentSpec]: Specs sorted by `(component_type, name)`.
    """
    registry = registry or _load_registry()
    specs = list(registry.specs_by_key.values())
    if component_type is not None:
        specs = [spec for spec in specs if spec.component_type == component_type]
    return sorted(specs, key=lambda spec: (spec.component_type, spec.name))
