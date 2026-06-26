#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def run_exploration_gui(*args, **kwargs):
    from .app import run_exploration_gui as _run_exploration_gui

    return _run_exploration_gui(*args, **kwargs)


def __getattr__(name):
    if name == "DatasetExplorer":
        from .dataset_explorer import DatasetExplorer

        return DatasetExplorer
    raise AttributeError(f"module 'exploration' has no attribute {name!r}")


__all__ = ["DatasetExplorer", "run_exploration_gui"]
