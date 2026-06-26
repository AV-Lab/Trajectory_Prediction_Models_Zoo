#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import threading
import time


_TRUE_VALUES = {"1", "true", "yes", "on", "debug"}
_PRINT_LOCK = threading.Lock()


def gui_debug_enabled():
    value = os.environ.get("TRAJZOO_GUI_DEBUG", "")
    return value.strip().lower() in _TRUE_VALUES


class GuiDebugTimer:
    def __init__(self, name, enabled=None):
        self.name = str(name)
        self.enabled = gui_debug_enabled() if enabled is None else bool(enabled)
        self.started_at = time.perf_counter()

    def log(self, message, started_at=None):
        if not self.enabled:
            return
        now = time.perf_counter()
        duration = ""
        if started_at is not None:
            duration = f" ({(now - started_at) * 1000.0:.1f} ms)"
        with _PRINT_LOCK:
            print(f"[{self.name} +{now - self.started_at:8.3f}s] {message}{duration}", flush=True)
