#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Component registry public API.

Datasets, models, heads, losses, optimizers, preprocessors, postprocessors,
schedulers, dataloaders, trajectory_encoders, map_preprocessors,
interaction_preprocessors, and interaction_encoders are all declared as YAML
specs under `core/training/registry/specs/` and built through this package:
`build_component(component_type, cfg, ...)` resolves and instantiates one,
`fetch_component`/`list_component_names` inspect YAML-declared specs, and
`validate_params` checks a param dict against a spec without building
anything.
"""

from .builders import (
    build_component,
    build_from_yaml,
    build_head,
    build_loss,
    build_model,
    build_trainer,
    component_config,
    resolve_component_config,
)
from .spec import ComponentSpec, ParamSpec
from .fetch import fetch_component, list_component_names, list_component_specs, list_component_types
from .validate import (
    is_none_name,
    validate_component_config,
    validate_compatible,
    validate_nested_compatible,
    validate_params,
)

__all__ = [
    "ComponentSpec",
    "ParamSpec",
    "build_component",
    "build_from_yaml",
    "build_head",
    "build_loss",
    "build_model",
    "build_trainer",
    "component_config",
    "fetch_component",
    "is_none_name",
    "list_component_names",
    "list_component_specs",
    "list_component_types",
    "resolve_component_config",
    "validate_component_config",
    "validate_compatible",
    "validate_nested_compatible",
    "validate_params",
]
