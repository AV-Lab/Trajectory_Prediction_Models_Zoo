#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command-line helper for inspecting YAML-declared registry specs.
"""

import argparse

from .fetch import fetch_component, list_component_names, list_component_specs, list_component_types


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m training.registry",
        description="Inspect TrajZoo component specs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List component specs.")
    list_parser.add_argument("component_type", nargs="?", help="Optional component type.")
    list_parser.add_argument("--params", action="store_true", help="Show params under each component.")
    list_parser.set_defaults(func=_cmd_list)

    show_parser = subparsers.add_parser("show", help="Show one component spec.")
    show_parser.add_argument("component_type")
    show_parser.add_argument("name")
    show_parser.set_defaults(func=_cmd_show)

    params_parser = subparsers.add_parser("params", help="Show one component's params.")
    params_parser.add_argument("component_type")
    params_parser.add_argument("name")
    params_parser.set_defaults(func=_cmd_params)

    compatible_parser = subparsers.add_parser("compatible", help="Show one component's compatibility block.")
    compatible_parser.add_argument("component_type")
    compatible_parser.add_argument("name")
    compatible_parser.set_defaults(func=_cmd_compatible)

    args = parser.parse_args(argv)
    args.func(args)


def _cmd_list(args):
    component_type = _normalize_component_type(args.component_type) if args.component_type else None
    if component_type is None:
        for current_type in list_component_types():
            names = ", ".join(list_component_names(current_type, include_aliases=False))
            print(f"{current_type}: {names}")
        return

    specs = list_component_specs(component_type)
    if not specs:
        valid = ", ".join(list_component_types())
        raise SystemExit(f"Unknown component type: {args.component_type}. Expected one of: {valid}.")

    for spec in specs:
        print(f"{spec.name}")
        if spec.aliases:
            print(f"  aliases: {', '.join(spec.aliases)}")
        if args.params:
            _print_params(spec, indent="  ")


def _cmd_show(args):
    spec = _fetch(args.component_type, args.name)
    print(f"{spec.component_type}/{spec.name}")
    if spec.aliases:
        print(f"aliases: {', '.join(spec.aliases)}")
    if spec.class_path:
        print(f"class_path: {spec.class_path}")
    if spec.description:
        print(f"description: {spec.description}")

    _print_params(spec)
    _print_block("compatibility", spec.compatibility)
    _print_block("contracts", spec.contracts)


def _cmd_params(args):
    spec = _fetch(args.component_type, args.name)
    print(f"{spec.component_type}/{spec.name} params")
    _print_params(spec)


def _cmd_compatible(args):
    spec = _fetch(args.component_type, args.name)
    print(f"{spec.component_type}/{spec.name} compatibility")
    _print_block("compatibility", spec.compatibility)


def _fetch(component_type, name):
    return fetch_component(_normalize_component_type(component_type), name)


def _normalize_component_type(component_type):
    component_type = str(component_type).strip()
    types = set(list_component_types())
    if component_type in types:
        return component_type
    if component_type.endswith("s") and component_type[:-1] in types:
        return component_type[:-1]
    return component_type


def _print_params(spec, indent=""):
    if not spec.params:
        print(f"{indent}params: none")
        return

    print(f"{indent}params:")
    for name, param in spec.params.items():
        flags = []
        flags.append("required" if param.required else "optional")
        flags.append(f"type={param.type}")
        if param.default is not None:
            flags.append(f"default={param.default!r}")
        if param.choices:
            flags.append(f"choices={list(param.choices)!r}")

        print(f"{indent}  {name}: {', '.join(flags)}")
        if param.description:
            print(f"{indent}    {param.description}")


def _print_block(title, value):
    print(f"{title}:")
    if not value:
        print("  none")
        return
    _print_value(value, indent="  ")


def _print_value(value, indent):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list, tuple)):
                print(f"{indent}{key}:")
                _print_value(item, indent=f"{indent}  ")
            else:
                print(f"{indent}{key}: {item}")
        return

    if isinstance(value, (list, tuple)):
        if not value:
            print(f"{indent}none")
            return
        for item in value:
            print(f"{indent}- {item}")
        return

    print(f"{indent}{value}")
