#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def run_inspection_gui(*args, **kwargs):
    from .app import run_inspection_gui as _run_inspection_gui

    return _run_inspection_gui(*args, **kwargs)


def __getattr__(name):
    if name == "PredictionExplorer":
        from .prediction import PredictionExplorer

        return PredictionExplorer
    if name == "DatasetExplorer":
        from .explorer import DatasetExplorer

        return DatasetExplorer
    if name == "AsyncDatasetExplorer":
        from .explorer import AsyncDatasetExplorer

        return AsyncDatasetExplorer
    raise AttributeError(f"module 'gui' has no attribute {name!r}")


__all__ = ["PredictionExplorer", "DatasetExplorer", "AsyncDatasetExplorer", "run_inspection_gui"]
