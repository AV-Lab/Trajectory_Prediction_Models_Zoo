#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def run_gui(inspector):
    from visualization.vispy_window import VispyInspectionWindow

    window = VispyInspectionWindow(inspector)
    window.run()
