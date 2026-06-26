#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def run_inspection_gui(*args, **kwargs):
    from .app import run_inspection_gui as _run_inspection_gui

    return _run_inspection_gui(*args, **kwargs)


def __getattr__(name):
    if name == "ScenarioInspector":
        from .prediction_inspector import ScenarioInspector

        return ScenarioInspector
    raise AttributeError(f"module 'gui' has no attribute {name!r}")


__all__ = ["ScenarioInspector", "run_inspection_gui"]
