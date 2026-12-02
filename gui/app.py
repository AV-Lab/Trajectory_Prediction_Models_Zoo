#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .visualization.vispy_window import VispyInspectionWindow


def run_gui(inspector):
    """Open the shared VisPy inspection window for a GUI provider.

    Args:
        inspector: Dataset or prediction provider consumed by the window.

    Returns:
        None
    """

    window = VispyInspectionWindow(inspector)
    window.run()
