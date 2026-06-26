#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time

from gui.debug_timing import GuiDebugTimer


def run_gui(inspector, backend="vispy"):
    debug = GuiDebugTimer("trajzoo-runner")
    run_started = time.perf_counter()
    debug.log(f"run_gui begin backend={backend}")

    backend = (backend or "vispy").lower()
    if backend != "vispy":
        raise ValueError(f"Unsupported GUI backend: {backend}")

    step_started = time.perf_counter()
    from visualization.vispy_window import VispyInspectionWindow
    debug.log("import VispyInspectionWindow", step_started)

    step_started = time.perf_counter()
    window = VispyInspectionWindow(inspector)
    debug.log("VispyInspectionWindow constructed", step_started)

    step_started = time.perf_counter()
    window.run()
    debug.log("window.run returned", step_started)
    debug.log("run_gui complete", run_started)
