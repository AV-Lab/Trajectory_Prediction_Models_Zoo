#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import queue
import threading
import time
from collections import OrderedDict

import numpy as np

from gui.debug_timing import GuiDebugTimer
from visualization.vispy_camera import CameraController
from visualization.vispy_frame import FrameDataBuilder
from visualization.vispy_overlay import OverlayController
from visualization.vispy_scene import SceneVisualLayer
from visualization.vispy_support import (
    DEFAULT_CAMERA_DISTANCE,
    DEFAULT_CAMERA_ELEVATION,
    DROPDOWN_VISIBLE_ITEMS,
    LIDAR_RANGE as DEFAULT_LIDAR_RANGE,
    PLAYBACK_INTERVAL_SECONDS as DEFAULT_PLAYBACK_INTERVAL_SECONDS,
    POINT_SIZE as DEFAULT_POINT_SIZE,
    _event_button,
    _event_pos,
    disable_scene_picking,
    is_image_mode,
    is_lidar_mode,
    require_vispy,
)


class VispyInspectionWindow:
    UI_TICK_SECONDS = 1.0 / 30.0
    BUSY_OVERLAY_DELAY_SECONDS = 2.0
    PLAYBACK_INTERVAL_SECONDS = DEFAULT_PLAYBACK_INTERVAL_SECONDS
    POINT_SIZE = DEFAULT_POINT_SIZE
    LIDAR_RANGE = DEFAULT_LIDAR_RANGE
    DEFAULT_CAMERA_DISTANCE = DEFAULT_CAMERA_DISTANCE
    DEFAULT_CAMERA_ELEVATION = DEFAULT_CAMERA_ELEVATION
    FRAME_RESULT_CACHE_SIZE = 96
    PREFETCH_FRAMES = 12
    DRAW_PAYLOAD_CACHE_SIZE = 128
    PLAYBACK_BUFFER_LOW_WATERMARK = 3
    PLAYBACK_BUFFER_HIGH_WATERMARK = 12
    VISUAL_COMMIT_STEP_BUDGET_SECONDS = 1.0 / 120.0
    HOVER_UPDATE_INTERVAL_SECONDS = 1.0 / 20.0
    HOVER_UPDATE_MIN_PIXELS = 4.0

    def __init__(self, inspector, width=1680, height=940, backend="glfw"):
        self.debug = GuiDebugTimer("trajzoo-gui")
        self._last_debug_loading_state = None
        init_started = time.perf_counter()
        self.debug.log("window init begin")

        step_started = time.perf_counter()
        self.app, self.scene, self.STTransform = require_vispy(backend)
        self.debug.log(f"require_vispy backend={backend}", step_started)

        step_started = time.perf_counter()
        self.inspector = inspector
        self.scene_names = list(inspector.scene_names)
        self.scene_idx = 0
        self.selected_scene = self.scene_names[0] if self.scene_names else None
        self.frame_offset = 0
        self.video_loaded = False
        self.is_playing = False
        self.playback_finished = False
        self.playback_buffering = False
        self.show_context_agents = False
        self.busy = False
        self.busy_started_at = None
        self.drag_button = None
        self.last_mouse_pos = None
        self.last_hover_pos = None
        self.last_hover_update_at = 0.0
        self.last_result = None
        self.last_unfiltered_result = None
        self.last_stats = {}
        self.point_size = float(self.POINT_SIZE)
        self.lidar_range = float(self.LIDAR_RANGE)
        self.closed = False
        self.timer = None
        self.draw_generation = 0
        self.autoplay_generation = None
        self.next_playback_time = None
        self.pending_results = queue.Queue()
        self.worker = None
        self.prefetch_worker = None
        self.visual_commit = None
        self.inspector_loading_started = False
        self.buffer_generation = 0
        self.first_draw_logged = False
        self.frame_result_cache = OrderedDict()
        self.draw_payload_cache = OrderedDict()
        self.frame_cache_lock = threading.Lock()
        self.draw_cache_lock = threading.Lock()
        self.frame_builder_lock = threading.Lock()
        self.debug.log(f"python state init scenes={len(self.scene_names)}", step_started)

        step_started = time.perf_counter()
        self.canvas = self.scene.SceneCanvas(
            keys=None,
            show=False,
            bgcolor="black",
            size=(width, height),
            title="TrajZoo Inspection",
        )
        disable_scene_picking(self.canvas)
        self.debug.log("SceneCanvas created", step_started)

        step_started = time.perf_counter()
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = self.scene.cameras.TurntableCamera(
            fov=60.0,
            elevation=self.DEFAULT_CAMERA_ELEVATION,
            azimuth=-90.0,
            distance=self.DEFAULT_CAMERA_DISTANCE,
            center=(0.0, 0.0, 0.0),
        )
        self.debug.log("view and camera created", step_started)

        step_started = time.perf_counter()
        self.camera = CameraController(self.view, self.canvas, self.canvas_size)
        self.scene_layer = SceneVisualLayer(
            self.scene,
            self.view,
            self.canvas,
            self.STTransform,
            self.camera,
        )
        self.debug.log("scene layer created", step_started)

        step_started = time.perf_counter()
        self.frame_builder = FrameDataBuilder(self.current_viz_mode, lambda: self.scene_layer.image_size)
        self.overlay = OverlayController(self, self.scene, self.canvas)
        self.debug.log("frame builder and overlay created", step_started)

        step_started = time.perf_counter()
        self._connect_events()
        self.overlay.layout()
        self.overlay.update(status=self.loading_status_text())
        self.debug.log("events connected and overlay painted", step_started)

        step_started = time.perf_counter()
        self.timer = self.app.Timer(self.UI_TICK_SECONDS, connect=self._on_timer)
        self.timer.start()
        self.debug.log("timer started", step_started)
        self.debug.log("window init complete", init_started)

    def run(self):
        try:
            step_started = time.perf_counter()
            self.canvas.show()
            self.debug.log("canvas.show", step_started)

            step_started = time.perf_counter()
            self._start_inspector_loading_if_needed()
            self.debug.log("start inspector loading", step_started)

            self.debug.log("app.run enter")
            self.app.run()
            self.debug.log("app.run exit")
        except KeyboardInterrupt:
            self._shutdown_app()
            raise
        finally:
            self._on_close()

    def _connect_events(self):
        self.canvas.events.resize.connect(lambda event: self.overlay.layout())
        if hasattr(self.canvas.events, "draw"):
            self.canvas.events.draw.connect(self._on_canvas_draw)
        if hasattr(self.canvas.events, "close"):
            self.canvas.events.close.connect(self._on_close)
        self.canvas.events.key_press.connect(self._on_key_press)
        self.canvas.events.mouse_press.connect(self._on_mouse_press)
        self.canvas.events.mouse_release.connect(self._on_mouse_release)
        self.canvas.events.mouse_move.connect(self._on_mouse_move)
        self.canvas.events.mouse_wheel.connect(self._on_mouse_wheel)

    def _on_canvas_draw(self, event=None):
        if self.first_draw_logged:
            return
        self.first_draw_logged = True
        self.debug.log(
            f"first canvas draw controls={len(getattr(self.overlay, 'control_visuals', []))} "
            f"batched_text=control,left,right,status,busy"
        )

    def _on_close(self, event=None):
        self.closed = True
        self.is_playing = False
        self.busy = False
        self.playback_buffering = False
        self.busy_started_at = None
        self.visual_commit = None
        self.autoplay_generation = None
        self.next_playback_time = None
        self.draw_generation += 1
        self.buffer_generation += 1
        self._clear_pending_results()
        self._stop_timer()

    def _shutdown_app(self):
        try:
            self.canvas.close()
        except Exception:
            pass
        try:
            self.app.quit()
        except Exception:
            pass

    def _start_inspector_loading_if_needed(self):
        if self.inspector_loading_started:
            return
        start_loading = getattr(self.inspector, "start_loading", None)
        if start_loading is None:
            return
        self.inspector_loading_started = True
        try:
            start_loading()
            self._debug_loading_state("after start_loading")
        except Exception as exc:
            try:
                self.inspector.loading_error = str(exc)
                self.inspector.is_loading = False
            except Exception:
                pass

    def _stop_timer(self):
        timer = getattr(self, "timer", None)
        if timer is None:
            return
        try:
            timer.stop()
        except Exception:
            pass

    def inspect_selected(self):
        self._sync_inspector_state()
        if self.is_dataset_loading():
            return
        if self.selected_scene is None:
            return
        self.overlay.dropdown_open = False
        self._cancel_inflight_draw(clear_busy=True)
        self.buffer_generation += 1
        self.video_loaded = True
        self.frame_offset = 0
        self.playback_finished = False
        self.playback_buffering = False
        self.last_result = None
        self.last_unfiltered_result = None
        self.last_stats = {}
        with self.frame_cache_lock:
            self.frame_result_cache.clear()
        with self.draw_cache_lock:
            self.draw_payload_cache.clear()
        self.scene_layer.clear(clear_overlay=False)
        self.overlay.hide_hover()
        self.camera.reset_offset()
        self.frame_builder.reset_origin()
        self.is_playing = False
        self.autoplay_generation = None
        self.next_playback_time = None
        self._request_draw_current(reset_camera=True, autoplay=False)
        self.update_overlay()

    def toggle_dropdown(self):
        self._sync_inspector_state()
        if not self.scene_names:
            return
        self.overlay.dropdown_open = not self.overlay.dropdown_open
        if self.overlay.dropdown_open:
            visible = min(DROPDOWN_VISIBLE_ITEMS, len(self.scene_names))
            self.overlay.dropdown_start = max(
                0,
                min(self.scene_idx - visible // 2, max(0, len(self.scene_names) - visible)),
            )
        self.overlay.layout()

    def select_scene_from_dropdown(self, idx):
        self.overlay.dropdown_open = False
        self.select_scene(idx)

    def select_scene(self, idx):
        if not self.scene_names:
            return
        self._cancel_inflight_draw(clear_busy=True)
        self.scene_idx = max(0, min(len(self.scene_names) - 1, int(idx)))
        self.selected_scene = self.scene_names[self.scene_idx]
        self.is_playing = False
        self.playback_buffering = False
        self.autoplay_generation = None
        self.next_playback_time = None
        self.buffer_generation += 1
        self.overlay.layout()
        self.update_overlay()

    def _cancel_inflight_draw(self, clear_busy=False):
        self.draw_generation += 1
        self.visual_commit = None
        self.autoplay_generation = None
        self._clear_pending_results()
        if clear_busy:
            self.busy = False
            self.busy_started_at = None

    def toggle_context_agents(self):
        self.debug.log(
            f"context toggle requested video_loaded={self.video_loaded} "
            f"busy={self.busy} current={self.show_context_agents}"
        )
        if not self.video_loaded or self.busy:
            self.debug.log("context toggle ignored")
            return
        self.is_playing = False
        self.playback_buffering = False
        self.autoplay_generation = None
        self.next_playback_time = None
        self.playback_finished = False
        self._clear_pending_results()
        self.show_context_agents = not self.show_context_agents
        self.debug.log(f"context toggle applied current={self.show_context_agents}")
        self._request_draw_current(reset_camera=False, agent_only=True)
        self.update_overlay()

    def toggle_playback(self):
        if not self.video_loaded:
            return
        if self.is_playing:
            self.is_playing = False
            self.playback_buffering = False
            self.autoplay_generation = None
            self.next_playback_time = None
            self.playback_finished = False
        elif self.busy:
            return
        else:
            if self.playback_finished:
                self.frame_offset = 0
                self.playback_finished = False
            self.is_playing = len(self.scene_indices()) > 1
            self.playback_buffering = False
            self.next_playback_time = time.monotonic()
            if not self.busy:
                self._request_draw_current(reset_camera=False, autoplay=True)
        self.update_overlay()

    def prev_frame(self):
        if not self.video_loaded or self.is_playing or self.busy:
            return
        self.playback_finished = False
        self.frame_offset = max(0, self.frame_offset - 1)
        self._request_draw_current(reset_camera=False)

    def next_frame(self):
        if not self.video_loaded or self.is_playing or self.busy:
            return
        count = len(self.scene_indices())
        self.playback_finished = False
        self.frame_offset = min(max(0, count - 1), self.frame_offset + 1)
        self._request_draw_current(reset_camera=False)

    def top_view(self):
        self.camera.top_view(image_mode=self.is_image_mode())

    def front_view(self):
        self.camera.front_view()

    def left_view(self):
        self.camera.left_view()

    def right_view(self):
        self.camera.right_view()

    def rotate_view(self, degrees):
        self.camera.rotate(degrees)

    def tilt_view(self, degrees):
        self.camera.tilt(degrees)

    def move_view(self, screen_dx=0.0, screen_dy=0.0):
        self.camera.move(screen_dx, screen_dy)

    def redraw_lidar_for_slider(self):
        if self.last_result is None:
            return
        self.scene_layer.redraw_lidar(
            self.last_result.get("point_cloud"),
            self.lidar_range,
            self.point_size,
        )

    def _on_timer(self, event):
        self._sync_inspector_state()
        self._start_inspector_loading_if_needed()
        self._debug_loading_state("timer")
        if self.visual_commit is not None:
            self._advance_visual_commit()
            if self.busy:
                self.update_overlay(status="Rendering...")
            return

        self._consume_pending_result()
        if self.visual_commit is not None:
            self.update_overlay(status="Rendering...")
            return

        if self.busy:
            self.update_overlay(status="Rendering...")
            return
        if self.is_dataset_loading():
            self.update_overlay(status=self.loading_status_text())
            return
        if getattr(self.overlay, "status_message", "") == "Loading scenarios...":
            self.update_overlay(status="")
        if self.closed or not self.is_playing or self.busy or not self.video_loaded:
            return
        if self.playback_buffering:
            self.update_overlay(status="Buffering...")
            self._schedule_prefetch()
            if not self._playback_buffer_ready():
                return
            self.playback_buffering = False
            self.next_playback_time = time.monotonic()
            self.update_overlay(status="")
        now = time.monotonic()
        if self.next_playback_time is not None and now < self.next_playback_time:
            return
        count = len(self.scene_indices())
        if count <= 1:
            self.is_playing = False
            self.update_overlay()
            return
        if self.frame_offset >= count - 1:
            self.is_playing = False
            self.playback_finished = True
            self.update_overlay()
            return
        if self._should_buffer_before_next_frame():
            self.playback_buffering = True
            self.debug.log(
                f"playback buffering frame={self.frame_offset + 1} "
                f"ready={self._cached_contiguous_frames_ahead(self.frame_offset + 1, bool(self.show_context_agents))}"
            )
            self.update_overlay(status="Buffering...")
            self._schedule_prefetch()
            return
        self.frame_offset += 1
        self._request_draw_current(reset_camera=False, autoplay=True)

    def _request_draw_current(self, reset_camera=False, autoplay=False, agent_only=False):
        if self.closed or self.selected_scene is None or self.busy:
            return
        self.debug.log(
            f"request draw scene={self.selected_scene} frame={self.frame_offset} "
            f"context={self.show_context_agents} autoplay={autoplay} agent_only={agent_only}"
        )
        self.draw_generation += 1
        generation = self.draw_generation
        self.autoplay_generation = generation if autoplay else None
        scene_name = self.selected_scene
        frame_offset = self.frame_offset
        self.busy = True
        self.busy_started_at = time.monotonic()
        self.update_overlay(status="Rendering...")

        cached = self._cached_draw_payload(scene_name, frame_offset)
        if cached is not None:
            self.debug.log(
                f"draw cache hit scene={scene_name} frame={frame_offset} "
                f"context={self.show_context_agents}"
            )
            payload = {
                "generation": generation,
                "reset_camera": reset_camera,
                "autoplay": autoplay,
                "agent_only": agent_only,
                "error": None,
                **cached,
            }
            self.last_result = payload.get("result")
            self.last_unfiltered_result = payload.get("raw_result")
            self.last_stats = (self.last_result.get("stats") or {}) if self.last_result else {}
            self._start_visual_commit(payload)
            return

        self.worker = threading.Thread(
            target=self._prepare_frame_worker,
            args=(generation, scene_name, frame_offset, reset_camera, autoplay, agent_only),
            daemon=True,
        )
        self.worker.start()

    def _clear_pending_results(self):
        while True:
            try:
                self.pending_results.get_nowait()
            except queue.Empty:
                return

    def _draw_cache_key(self, scene_name, frame_offset, show_context=None):
        if show_context is None:
            show_context = self.show_context_agents
        return (
            str(scene_name),
            int(frame_offset),
            bool(show_context),
            self.current_viz_mode(),
            round(float(self.lidar_range), 3),
            round(float(self.point_size), 3),
        )

    def _cached_draw_payload(self, scene_name, frame_offset, show_context=None):
        cache_key = self._draw_cache_key(scene_name, frame_offset, show_context=show_context)
        with self.draw_cache_lock:
            cached = self.draw_payload_cache.get(cache_key)
            if cached is not None:
                self.draw_payload_cache.move_to_end(cache_key)
            return cached

    def _store_draw_payload(self, scene_name, frame_offset, payload, show_context=None):
        cache_key = self._draw_cache_key(scene_name, frame_offset, show_context=show_context)
        with self.draw_cache_lock:
            self.draw_payload_cache[cache_key] = payload
            self.draw_payload_cache.move_to_end(cache_key)
            while len(self.draw_payload_cache) > self.DRAW_PAYLOAD_CACHE_SIZE:
                self.draw_payload_cache.popitem(last=False)

    def _build_draw_payload(self, scene_name, frame_offset, builder=None, show_context=None):
        result = self._cached_frame_result(scene_name, frame_offset)
        if result is None:
            result = self.inspector.inspect_scene(scene_name, frame_offset)
            self._store_frame_result(scene_name, frame_offset, result)

        filtered = self._filter_result(result, show_context=show_context)
        if builder is None:
            with self.frame_builder_lock:
                arrays = self.frame_builder.build(filtered, self.lidar_range, self.point_size)
        else:
            arrays = builder.build(filtered, self.lidar_range, self.point_size)
        return {
            "raw_result": result,
            "result": filtered,
            "arrays": arrays,
        }

    def _ensure_draw_payload(self, scene_name, frame_offset, builder, show_context):
        if self._cached_draw_payload(scene_name, frame_offset, show_context=show_context) is not None:
            return
        payload = self._build_draw_payload(
            scene_name,
            frame_offset,
            builder=builder,
            show_context=show_context,
        )
        self._store_draw_payload(scene_name, frame_offset, payload, show_context=show_context)

    def _ensure_draw_payload_variants(self, scene_name, frame_offset, builder, primary_context):
        variants = [bool(primary_context), not bool(primary_context)]
        for show_context in variants:
            self._ensure_draw_payload(scene_name, frame_offset, builder, show_context)

    def _prepare_frame_worker(self, generation, scene_name, frame_offset, reset_camera, autoplay, agent_only):
        worker_started = time.perf_counter()
        self.debug.log(
            f"prepare frame worker begin generation={generation} "
            f"frame={frame_offset} agent_only={agent_only}"
        )
        try:
            # PyTorch on CPU uses all cores via MKL/OpenMP, which starves the glfw
            # event loop. Cap threads so the UI stays responsive.
            import torch
            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
        except Exception:
            pass
        try:
            cached = self._cached_draw_payload(scene_name, frame_offset)
            if cached is None:
                step_started = time.perf_counter()
                cached = self._build_draw_payload(scene_name, frame_offset)
                self.debug.log(f"build draw payload frame={frame_offset}", step_started)
                self._store_draw_payload(scene_name, frame_offset, cached)
            payload = {
                "generation": generation,
                "reset_camera": reset_camera,
                "autoplay": autoplay,
                "agent_only": agent_only,
                "error": None,
                **cached,
            }
        except Exception as exc:
            payload = {
                "generation": generation,
                "result": None,
                "arrays": None,
                "reset_camera": reset_camera,
                "autoplay": autoplay,
                "agent_only": agent_only,
                "error": exc,
            }
        self.debug.log(f"prepare frame worker enqueue generation={generation}", worker_started)
        self.pending_results.put(payload)

    def _consume_pending_result(self):
        if self.closed:
            return
        latest = None
        while True:
            try:
                latest = self.pending_results.get_nowait()
            except queue.Empty:
                break
        if latest is None:
            return
        self.debug.log(
            f"consume result generation={latest.get('generation')} "
            f"kind={latest.get('kind', 'frame')} error={latest.get('error') is not None}"
        )
        if int(latest["generation"]) != self.draw_generation:
            worker = getattr(self, "worker", None)
            if worker is None or not worker.is_alive():
                self.busy = False
                self.busy_started_at = None
                self.update_overlay()
            return

        error = latest.get("error")
        if error is not None:
            self.last_stats = {"message": str(error)}
            self.scene_layer.clear(clear_overlay=False)
            self.overlay.hide_hover()
        else:
            self.last_result = latest.get("result")
            self.last_unfiltered_result = latest.get("raw_result")
            self.last_stats = (self.last_result.get("stats") or {}) if self.last_result else {}
            self._start_visual_commit(latest)
            return

        self._finish_busy_draw(latest, schedule_prefetch=False)

    def should_show_busy_overlay(self):
        if self.is_dataset_loading():
            return True
        if self.playback_buffering:
            return True
        if not self.busy or self.busy_started_at is None:
            return False
        return (time.monotonic() - float(self.busy_started_at)) >= self.BUSY_OVERLAY_DELAY_SECONDS

    def is_interaction_blocked(self):
        return self.should_show_busy_overlay()

    def _should_buffer_before_next_frame(self):
        next_offset = int(self.frame_offset) + 1
        indices = self.scene_indices()
        if next_offset >= len(indices):
            return False
        remaining = len(indices) - next_offset
        ready = self._cached_contiguous_frames_ahead(next_offset, bool(self.show_context_agents))
        if ready <= 0:
            return True
        if remaining > self.PLAYBACK_BUFFER_LOW_WATERMARK and ready < self.PLAYBACK_BUFFER_LOW_WATERMARK:
            return True
        return False

    def _playback_buffer_ready(self):
        next_offset = int(self.frame_offset) + 1
        indices = self.scene_indices()
        if next_offset >= len(indices):
            return True
        remaining = len(indices) - next_offset
        target = min(self.PLAYBACK_BUFFER_HIGH_WATERMARK, remaining)
        ready = self._cached_contiguous_frames_ahead(next_offset, bool(self.show_context_agents))
        return ready >= target

    def _cached_contiguous_frames_ahead(self, start_offset, show_context):
        indices = self.scene_indices()
        ready = 0
        for frame_offset in range(max(0, int(start_offset)), len(indices)):
            if self._cached_draw_payload(self.selected_scene, frame_offset, show_context=show_context) is None:
                break
            ready += 1
        return ready

    def _sync_inspector_state(self):
        scene_names = list(getattr(self.inspector, "scene_names", []) or [])
        if scene_names != self.scene_names:
            self.debug.log(f"scene list changed {len(self.scene_names)} -> {len(scene_names)}")
            previous = self.selected_scene
            self.scene_names = scene_names
            if previous in self.scene_names:
                self.scene_idx = self.scene_names.index(previous)
                self.selected_scene = previous
            elif self.scene_names:
                self.scene_idx = 0
                self.selected_scene = self.scene_names[0]
            else:
                self.scene_idx = 0
                self.selected_scene = None
            self.overlay.dropdown_open = False
            self.overlay.layout()

        error = getattr(self.inspector, "loading_error", None)
        if error and not self.scene_names:
            self.last_stats = {"message": str(error)}

    def _debug_loading_state(self, source):
        state = (
            bool(getattr(self.inspector, "is_loading", False)),
            len(getattr(self.inspector, "scene_names", []) or []),
            str(getattr(self.inspector, "loading_message", "") or ""),
            str(getattr(self.inspector, "loading_error", "") or ""),
        )
        if state == self._last_debug_loading_state:
            return
        self._last_debug_loading_state = state
        is_loading, scene_count, message, error = state
        self.debug.log(
            f"loading state {source}: loading={is_loading} scenes={scene_count} "
            f"message={message!r} error={error!r}"
        )

    def is_dataset_loading(self):
        return bool(getattr(self.inspector, "is_loading", False))

    def loading_status_text(self):
        if self.is_dataset_loading():
            return str(getattr(self.inspector, "loading_message", None) or "Loading scenarios...")
        error = getattr(self.inspector, "loading_error", None)
        if error:
            return str(error)
        return ""

    def _start_visual_commit(self, latest):
        generation = int(latest["generation"])
        agent_only = bool(latest.get("agent_only")) and not bool(latest.get("reset_camera"))
        if agent_only and self.scene_layer.can_apply_agent_data(latest["arrays"]):
            self.debug.log("visual commit agent_only=True immediate=True")
            try:
                self.scene_layer.apply_agent_data(latest["arrays"])
            except Exception as exc:
                self.last_stats = {"message": str(exc)}
                self.scene_layer.clear(clear_overlay=False)
                self.overlay.hide_hover()
                self._finish_busy_draw(latest, schedule_prefetch=False)
                return
            self._finish_busy_draw(latest, schedule_prefetch=True)
            return

        steps = self.scene_layer.iter_apply_draw_data(
            latest["arrays"],
            reset_camera=bool(latest.get("reset_camera")),
            lidar_visible=self.drag_button is None,
        )
        self.debug.log(f"visual commit agent_only={agent_only} immediate=False")
        self.visual_commit = {
            "generation": generation,
            "autoplay": bool(latest.get("autoplay")),
            "agent_only": agent_only,
            "steps": steps,
        }
        self.update_overlay(status="Rendering...")
        self.canvas.update()

    def _advance_visual_commit(self):
        commit = self.visual_commit
        if commit is None:
            return False

        if self.closed or int(commit["generation"]) != self.draw_generation:
            self.visual_commit = None
            self.busy = False
            self.busy_started_at = None
            self.update_overlay()
            return False

        deadline = time.monotonic() + self.VISUAL_COMMIT_STEP_BUDGET_SECONDS
        while True:
            try:
                next(commit["steps"])
            except StopIteration:
                self.visual_commit = None
                self._finish_busy_draw(commit, schedule_prefetch=True)
                return False
            except Exception as exc:
                self.visual_commit = None
                self.last_stats = {"message": str(exc)}
                self.scene_layer.clear(clear_overlay=False)
                self.overlay.hide_hover()
                self._finish_busy_draw(commit, schedule_prefetch=False)
                return False

            self.canvas.update()
            if time.monotonic() >= deadline:
                return True

    def _finish_busy_draw(self, payload, schedule_prefetch):
        self.busy = False
        self.busy_started_at = None
        generation = int(payload["generation"])
        if payload.get("autoplay") and self.autoplay_generation == generation:
            self.is_playing = len(self.scene_indices()) > 1
            self.autoplay_generation = None
            self.next_playback_time = time.monotonic() + self.PLAYBACK_INTERVAL_SECONDS
        self.update_overlay()
        if schedule_prefetch:
            self._schedule_prefetch()

    def _frame_cache_key(self, scene_name, frame_offset):
        return str(scene_name), int(frame_offset)

    def _cached_frame_result(self, scene_name, frame_offset):
        cache_key = self._frame_cache_key(scene_name, frame_offset)
        with self.frame_cache_lock:
            cached = self.frame_result_cache.get(cache_key)
            if cached is not None:
                self.frame_result_cache.move_to_end(cache_key)
            return cached

    def _store_frame_result(self, scene_name, frame_offset, result):
        cache_key = self._frame_cache_key(scene_name, frame_offset)
        with self.frame_cache_lock:
            self.frame_result_cache[cache_key] = result
            self.frame_result_cache.move_to_end(cache_key)
            while len(self.frame_result_cache) > self.FRAME_RESULT_CACHE_SIZE:
                self.frame_result_cache.popitem(last=False)

    def _schedule_prefetch(self):
        if self.closed or self.selected_scene is None:
            return
        worker = getattr(self, "prefetch_worker", None)
        if worker is not None and worker.is_alive():
            return
        scene_name = self.selected_scene
        start_offset = int(self.frame_offset)
        generation = int(self.buffer_generation)
        with self.frame_builder_lock:
            builder = self.frame_builder.clone()
        show_context = bool(self.show_context_agents)
        self.prefetch_worker = threading.Thread(
            target=self._prefetch_frames_worker,
            args=(generation, scene_name, start_offset, builder, show_context),
            daemon=True,
        )
        self.prefetch_worker.start()

    def _prefetch_frames_worker(self, generation, scene_name, start_offset, builder, show_context):
        try:
            import torch
            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
        except Exception:
            pass
        indices = self.inspector.scene_to_indices.get(scene_name, [])
        if not indices:
            return
        end_offset = min(len(indices), int(start_offset) + max(self.PREFETCH_FRAMES, self.PLAYBACK_BUFFER_HIGH_WATERMARK) + 1)
        self.debug.log(
            f"prefetch begin scene={scene_name} frames={int(start_offset)}:{end_offset} "
            f"primary_context={show_context}"
        )
        prepared = 0
        for frame_offset in range(max(0, int(start_offset)), end_offset):
            if self.closed or int(generation) != self.buffer_generation:
                self.debug.log("prefetch canceled")
                return
            try:
                self._ensure_draw_payload_variants(
                    scene_name,
                    frame_offset,
                    builder,
                    primary_context=show_context,
                )
                prepared += 1
            except Exception:
                self.debug.log(f"prefetch failed frame={frame_offset}")
                return
        target_ready = self._cached_frames_in_range(scene_name, start_offset, end_offset, show_context=False)
        context_ready = self._cached_frames_in_range(scene_name, start_offset, end_offset, show_context=True)
        self.debug.log(
            f"prefetch complete frames={prepared} "
            f"cache target_only={target_ready} context={context_ready}"
        )

    def _cached_frames_in_range(self, scene_name, start_offset, end_offset, show_context):
        ready = 0
        for frame_offset in range(max(0, int(start_offset)), int(end_offset)):
            if self._cached_draw_payload(scene_name, frame_offset, show_context=show_context) is not None:
                ready += 1
        return ready

    def _drain_ui_events(self):
        try:
            self.canvas.update()
            self.app.process_events()
        except Exception:
            pass

    def _filter_result(self, result, show_context=None):
        if show_context is None:
            show_context = self.show_context_agents
        result = dict(result or {})
        items = list(result.get("items") or [])
        if show_context:
            items = [
                item for item in items
                if bool(item.get("target_agent", True)) or bool(item.get("use_as_context", True))
            ]
        else:
            items = [item for item in items if bool(item.get("target_agent", True))]
        result["items"] = items
        result["stats"] = self._stats_for_items(result.get("stats") or {}, items)
        return result

    def _stats_for_items(self, stats, items):
        stats = dict(stats or {})
        stats["num_objects"] = len(items)
        ades = [
            float(item["ade"])
            for item in items
            if item.get("ade") is not None and np.isfinite(float(item["ade"]))
        ]
        fdes = [
            float(item["error"])
            for item in items
            if item.get("error") is not None and np.isfinite(float(item["error"]))
        ]
        stats["mean_ade"] = float(np.mean(ades)) if ades else None
        stats["mean_fde"] = float(np.mean(fdes)) if fdes else None
        if fdes:
            worst = max(
                (item for item in items if item.get("error") is not None),
                key=lambda item: float(item["error"]),
            )
            stats["worst"] = {
                "track_id": worst.get("track_id"),
                "ade": worst.get("ade"),
                "fde": worst.get("error"),
            }
        else:
            stats["worst"] = None
        return stats

    def _on_key_press(self, event):
        key = str(event.key).lower()
        if self.is_interaction_blocked() and key != "escape":
            return
        if key == "space":
            self.toggle_playback()
        elif key == "n":
            self.next_frame()
        elif key == "p":
            self.prev_frame()
        elif key == "r":
            self.camera.reset()
        elif key == "escape":
            self.canvas.close()

    def _on_mouse_press(self, event):
        if self.is_interaction_blocked():
            self.overlay.release_control()
            self.overlay.set_hovered_control(None)
            self.overlay.hide_hover()
            return
        pos = _event_pos(event)
        if pos is None:
            return
        control = self.overlay.set_hovered_control_at(pos)
        slider_key = self.overlay.slider_at(pos)
        if slider_key is not None:
            self.overlay.active_slider_key = slider_key
            self.overlay.set_slider_from_pos(slider_key, pos)
            return
        if control is not None:
            if control.enabled:
                self.overlay.press_control(control)
                control.callback()
            return
        if self.overlay.dropdown_open:
            self.overlay.close_dropdown()
            return
        self.overlay.set_hovered_control(None)
        self.drag_button = _event_button(event)
        self.last_mouse_pos = pos
        self.overlay.hide_hover()
        if self.drag_button is not None:
            self.scene_layer.set_lidar_visible(False)

    def _on_mouse_release(self, event):
        self.overlay.release_control()
        was_dragging = self.drag_button is not None
        self.drag_button = None
        self.last_mouse_pos = None
        if was_dragging:
            self.scene_layer.set_lidar_visible(True)
            self.canvas.update()

    def _on_mouse_move(self, event):
        if self.is_interaction_blocked():
            return
        pos = _event_pos(event)
        if pos is None:
            return

        if self.overlay.active_slider_key is not None:
            self.overlay.set_slider_from_pos(self.overlay.active_slider_key, pos)
            return

        if self.drag_button is None:
            control = self.overlay.set_hovered_control_at(pos)
            if control is not None:
                self.overlay.hide_hover()
                return
            if self._point_in_overlay_panel(pos):
                self.overlay.hide_hover()
                return
            if not self._should_update_object_hover(pos):
                return
            self.overlay.update_hover(pos, self.scene_layer.hover_targets, self._world_to_screen_candidates)
            return

        self.overlay.set_hovered_control(None)
        if self.last_mouse_pos is None:
            self.last_mouse_pos = pos
            return
        delta = pos - self.last_mouse_pos
        self.last_mouse_pos = pos

        if self.drag_button == 1:
            self.camera.orbit_drag(delta)
        else:
            self.camera.pan_drag(delta)

    def _point_in_overlay_panel(self, pos):
        width, _ = self.canvas_size()
        x = float(pos[0])
        return x <= float(self.overlay.LEFT_WIDTH) or x >= float(width - self.overlay.RIGHT_WIDTH)

    def _should_update_object_hover(self, pos):
        now = time.monotonic()
        pos = np.asarray(pos, dtype=float)
        if self.last_hover_pos is None:
            self.last_hover_pos = pos
            self.last_hover_update_at = now
            return True
        moved = float(np.linalg.norm(pos - self.last_hover_pos))
        if moved < self.HOVER_UPDATE_MIN_PIXELS:
            return False
        if now - float(self.last_hover_update_at) < self.HOVER_UPDATE_INTERVAL_SECONDS:
            return False
        self.last_hover_pos = pos
        self.last_hover_update_at = now
        return True

    def _on_mouse_wheel(self, event):
        if self.is_interaction_blocked():
            return
        delta = getattr(event, "delta", None)
        if delta is None:
            return
        step = float(delta[1] if len(delta) > 1 else delta[0])
        if abs(step) < 1e-9:
            return
        pos = _event_pos(event)
        if self.overlay.dropdown_open and pos is not None and float(pos[0]) <= self.overlay.LEFT_WIDTH:
            self.overlay.scroll_dropdown(step)
            return
        self.camera.zoom_wheel(step)

    def _world_to_screen_candidates(self, point):
        candidates = []
        manual = self.camera.manual_world_to_screen(point)
        if manual is not None:
            candidates.append(manual)
        return candidates

    def play_label(self):
        if self.is_playing:
            return "Stop"
        if self.playback_finished:
            return "Replay"
        return "Play"

    def uses_lidar_controls(self):
        if bool(getattr(self.inspector, "no_lidar", False)):
            return False
        return self.is_lidar_mode()

    def current_viz_mode(self):
        return ((self.last_stats or {}).get("viz_mode") or getattr(self.inspector, "viz_mode", "") or "").lower()

    def is_lidar_mode(self):
        return is_lidar_mode(self.current_viz_mode())

    def is_image_mode(self):
        return is_image_mode(self.current_viz_mode())

    def scene_indices(self):
        if self.selected_scene is None:
            return []
        return self.inspector.scene_to_indices.get(self.selected_scene, [])

    def update_overlay(self, status=None):
        self.overlay.update(status=status)

    def canvas_size(self):
        try:
            size = getattr(self.canvas, "size", (1680, 940))
        except (AttributeError, TypeError):
            return 1680, 940
        if size is None:
            return 1680, 940
        return int(size[0]), int(size[1])
