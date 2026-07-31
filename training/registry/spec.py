#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data structures for the component registry.

Every trainable/pluggable piece of TrajZoo (dataset, model, loss, optimizer,
preprocessor, postprocessor, scheduler, dataloader, trajectory_encoder,
map_preprocessor, interaction_preprocessor, interaction_encoder, head) is
described by a YAML spec file under
`training/registry/specs/`. `ParamSpec`
models one constructor parameter of a component; `ComponentSpec` models the
whole component (its class, params, compatibility rules, and aliases).
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParamSpec:
    """
    Declared metadata for a single component constructor parameter.

    Attributes:
        name (str): Parameter name, matching the constructor keyword.
        type (str): One of "any", "bool", "dict", "float", "int", "list",
            "str". Used for CLI coercion and runtime type validation.
        default (Any): Default value applied when the caller does not
            supply one. This may explicitly be None.
        has_default (bool): Whether the YAML entry declares a `default` key.
        required (bool): If True, the param must be present after defaults
            and user overrides are merged.
        choices (tuple): Allowed values, or empty to allow any value of the
            declared type.
        description (str): Human-readable explanation, informational only.
    """

    name: str
    type: str
    default: Any = None
    has_default: bool = False
    required: bool = False
    choices: tuple = field(default_factory=tuple)
    description: str = ""

    @classmethod
    def from_dict(cls, name, data):
        """
        Build a ParamSpec from a parsed YAML param entry.

        Args:
            name (str): Parameter name (the YAML mapping key).
            data (dict or None): Parsed YAML value for this param (type,
                default, required, choices, description); None is treated
                as an empty mapping.

        Returns:
            ParamSpec: The constructed, immutable param spec.
        """
        data = data or {}
        choices = data.get("choices") or ()
        return cls(
            name=name,
            type=str(data.get("type", "any")),
            default=data.get("default"),
            has_default="default" in data,
            required=bool(data.get("required", False)),
            choices=tuple(choices),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class ComponentSpec:
    """
    Declared metadata for one registered component (e.g. a specific model
    or dataset implementation).

    Attributes:
        component_type (str): Registry namespace, e.g. "model", "dataset".
        name (str): Canonical component name.
        class_path (str): Dotted "module.ClassName" path to the constructor
            this spec builds.
        aliases (tuple): Alternate names that resolve to this same spec.
        description (str): Human-readable summary, informational only.
        params (dict): Mapping of param name to ParamSpec.
        contracts (dict): Free-form input/output contract metadata (e.g.
            which dataloader layout and keys a model expects).
        compatibility (dict): Cross-component compatibility rules such as
            compatible dataloaders, preprocessors, heads, losses, map encoders,
            and interaction encoders.
        metadata (dict): Free-form extras, e.g. `allow_extra_params`,
            `alias_params` (per-alias forced param overrides).
        spec_path (str): Filesystem path the spec was loaded from, kept for
            error messages.
    """

    component_type: str
    name: str
    class_path: str = ""
    aliases: tuple = field(default_factory=tuple)
    description: str = ""
    params: dict = field(default_factory=dict)
    contracts: dict = field(default_factory=dict)
    compatibility: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    spec_path: str = ""

    @classmethod
    def from_dict(cls, data, spec_path=""):
        """
        Build a ComponentSpec from a parsed YAML spec file.

        Args:
            data (dict): Parsed YAML content of the spec file.
            spec_path (str): Path the data was loaded from, used only for
                error messages.

        Returns:
            ComponentSpec: The constructed, immutable component spec.

        Raises:
            ValueError: If `data` is not a mapping, or is missing
                `component_type` or `name`.
        """
        if not isinstance(data, dict):
            raise ValueError(f"Component spec must be a mapping: {spec_path}")

        component_type = data.get("component_type")
        name = data.get("name")
        if not component_type:
            raise ValueError(f"Component spec is missing component_type: {spec_path}")
        if not name:
            raise ValueError(f"Component spec is missing name: {spec_path}")

        params = {
            param_name: ParamSpec.from_dict(param_name, param_data)
            for param_name, param_data in (data.get("params") or {}).items()
        }

        aliases = data.get("aliases") or ()
        metadata = dict(data.get("metadata") or {})
        if str(component_type) == "model":
            requires_checkpoint = metadata.get("requires_checkpoint")
            if not isinstance(requires_checkpoint, bool):
                raise ValueError(
                    "Model specs must declare Boolean "
                    f"metadata.requires_checkpoint: {spec_path}"
                )
        return cls(
            component_type=str(component_type),
            name=str(name),
            class_path=str(data.get("class_path", "")),
            aliases=tuple(str(alias) for alias in aliases),
            description=str(data.get("description", "")),
            params=params,
            contracts=dict(data.get("contracts") or {}),
            compatibility=dict(data.get("compatibility") or {}),
            metadata=metadata,
            spec_path=str(spec_path),
        )

    @property
    def names(self):
        """
        Return every name this spec is registered under.

        Returns:
            tuple[str]: The canonical name followed by all aliases.
        """
        return (self.name, *self.aliases)

    def defaults(self):
        """
        Return the default values declared for this component's params.

        Returns:
            dict: Mapping of every parameter with an explicit YAML default.
        """
        return {
            name: param.default
            for name, param in self.params.items()
            if param.has_default
        }
