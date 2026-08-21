#!/usr/bin/env python3
# -*- coding: utf-8 -*-

def __getattr__(name):
    if name == "DatasetExplorer":
        from .dataset_explorer import DatasetExplorer

        return DatasetExplorer
    raise AttributeError(f"module 'gui' has no attribute {name!r}")


__all__ = ["DatasetExplorer"]
