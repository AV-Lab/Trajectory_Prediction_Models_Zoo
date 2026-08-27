#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

from .vispy_utils import (
    BOX_COLOR,
    COV_COLOR,
    CURRENT_COLOR,
    EGO_BOX_COLOR,
    EGO_COLOR,
    GT_COLOR,
    LIDAR_COLOR,
    MAP_COLOR,
    MAP_LAYER_STYLES,
    MARKER_SIZE,
    PAST_COLOR,
    PRED_COLOR,
    TRACK_WIDTH,
    _preprocess_lidar,
)


class SceneVisualLayer:
    AGENT_LAYER_ORDER = {
        "past": 20,
        "ground_truth": 30,
        "prediction": 40,
        "covariance": 50,
        "current": 60,
    }

    def __init__(self, scene, view, canvas, transform_cls, camera_controller):
        self.scene = scene
        self.view = view
        self.canvas = canvas
        self.STTransform = transform_cls
        self.camera = camera_controller
        self.image_size = None
        self.world_origin = np.zeros(3, dtype=np.float32)
        self.hover_targets = []
        self.map_static_key = object()
        self._build_visuals()

    def _build_visuals(self):
        self.image = self.scene.visuals.Image(parent=self.view.scene)
        self.image.visible = False

        self.lidar = self.scene.visuals.Markers(parent=self.view.scene)
        self.ego = self.scene.visuals.Markers(parent=self.view.scene)
        self.current = self.scene.visuals.Markers(parent=self.view.scene)
        self.map_layer_lines = {
            key: self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
            for key in MAP_LAYER_STYLES
        }
        self.map_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
        self.past_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
        self.gt_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
        self.pred_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
        self.cov_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
        self.box_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")
        self.ego_box_lines = self.scene.visuals.Line(parent=self.view.scene, method="gl", connect="segments")

        self.past_lines.order = self.AGENT_LAYER_ORDER["past"]
        self.gt_lines.order = self.AGENT_LAYER_ORDER["ground_truth"]
        self.pred_lines.order = self.AGENT_LAYER_ORDER["prediction"]
        self.cov_lines.order = self.AGENT_LAYER_ORDER["covariance"]
        self.current.order = self.AGENT_LAYER_ORDER["current"]
        self._planar_agent_state = None

    def _configure_agent_layer_state(self, mode):
        planar = str(mode or "").lower() == "trajectory"
        if planar == self._planar_agent_state:
            return

        for visual in (
            self.past_lines,
            self.gt_lines,
            self.pred_lines,
            self.cov_lines,
            self.current,
        ):
            visual.set_gl_state("translucent", depth_test=not planar)
        self._planar_agent_state = planar

    def clear(self, clear_overlay=True, clear_static_map=True):
        empty = np.empty((0, 3), dtype=np.float32)
        for marker in (self.lidar, self.ego, self.current):
            marker.set_data(empty, size=1.0)
        for line, color, width in (
            (self.past_lines, PAST_COLOR, TRACK_WIDTH),
            (self.gt_lines, GT_COLOR, TRACK_WIDTH),
            (self.pred_lines, PRED_COLOR, TRACK_WIDTH),
            (self.cov_lines, COV_COLOR, 1.5),
            (self.box_lines, BOX_COLOR, 1.5),
            (self.ego_box_lines, EGO_BOX_COLOR, 1.8),
        ):
            line.set_data(pos=empty, color=color, width=width, connect="segments")
        if clear_static_map:
            self.map_lines.set_data(pos=empty, color=MAP_COLOR, width=1.4, connect="segments")
            for key, line in self.map_layer_lines.items():
                style = MAP_LAYER_STYLES[key]
                line.set_data(pos=empty, color=style["color"], width=style["width"], connect="segments")
            self.map_static_key = object()
        self.image.visible = False
        self.image_size = None
        self.hover_targets = []
        if clear_overlay:
            self.canvas.update()

    def apply_draw_data(self, arrays, reset_camera=False, lidar_visible=True):
        for _ in self.iter_apply_draw_data(arrays, reset_camera=reset_camera, lidar_visible=lidar_visible):
            pass
        self.canvas.update()

    def can_apply_agent_data(self, arrays):
        return self._same_world_origin(arrays.get("world_origin"))

    def apply_agent_data(self, arrays):
        for _ in self.iter_apply_agent_data(arrays):
            pass
        self.canvas.update()

    def set_uncertainty_visible(self, visible):
        self.cov_lines.visible = bool(visible)
        self.canvas.update()

    def iter_apply_agent_data(self, arrays):
        if not self._same_world_origin(arrays.get("world_origin")):
            yield from self.iter_apply_draw_data(
                arrays,
                reset_camera=False,
                lidar_visible=bool(getattr(self.lidar, "visible", True)),
            )
            return

        self._configure_agent_layer_state(arrays.get("mode"))

        self.current.set_data(
            arrays["current_pts"],
            face_color=self._array_color(
                arrays,
                "current_colors",
                CURRENT_COLOR,
                expected_len=len(arrays["current_pts"]),
            ),
            edge_color=None,
            size=MARKER_SIZE,
            symbol="disc",
        )
        yield

        self.past_lines.set_data(
            pos=arrays["past_pts"],
            color=self._array_color(
                arrays,
                "past_colors",
                PAST_COLOR,
                expected_len=len(arrays["past_pts"]),
            ),
            width=TRACK_WIDTH,
            connect="segments",
        )
        yield

        self.gt_lines.set_data(
            pos=arrays["gt_pts"],
            color=self._array_color(
                arrays,
                "gt_colors",
                GT_COLOR,
                expected_len=len(arrays["gt_pts"]),
            ),
            width=TRACK_WIDTH,
            connect="segments",
        )
        yield

        self.pred_lines.set_data(
            pos=arrays["pred_pts"],
            color=self._array_color(
                arrays,
                "pred_colors",
                PRED_COLOR,
                expected_len=len(arrays["pred_pts"]),
            ),
            width=TRACK_WIDTH,
            connect="segments",
        )
        yield

        self.cov_lines.set_data(
            pos=arrays["cov_pts"],
            color=self._array_color(
                arrays,
                "cov_colors",
                COV_COLOR,
                expected_len=len(arrays["cov_pts"]),
            ),
            width=1.5,
            connect="segments",
        )
        yield

        self.box_lines.set_data(
            pos=arrays["box_pts"],
            color=self._array_color(
                arrays,
                "box_colors",
                BOX_COLOR,
                expected_len=len(arrays["box_pts"]),
            ),
            width=1.5,
            connect="segments",
        )
        yield

        self.hover_targets = arrays["hover_targets"]
        self.canvas.update()
        yield

    def iter_apply_draw_data(self, arrays, reset_camera=False, lidar_visible=True):
        self._configure_agent_layer_state(arrays.get("mode"))
        self.world_origin = arrays["world_origin"]

        image_info = arrays.get("image_info")
        if image_info is not None:
            self.image.set_data(image_info["data"])
            h, w = image_info["h"], image_info["w"]
            self.image_size = (float(w), float(h))
            self.image.transform = self.STTransform(
                scale=(1.0, -1.0),
                translate=(-w / 2.0, h / 2.0),
            )
            self.image.visible = True
        else:
            self.image.visible = False
            self.image_size = None
        yield

        self.lidar.set_data(
            arrays["lidar_pts"],
            face_color=LIDAR_COLOR,
            edge_color=None,
            size=arrays["point_size"],
            symbol="disc",
        )
        self.lidar.visible = bool(lidar_visible)
        yield

        self.ego.set_data(
            arrays["ego_pts"],
            face_color=EGO_COLOR,
            edge_color=None,
            size=MARKER_SIZE + 4.0,
            symbol="disc",
        )
        yield

        self.ego_box_lines.set_data(
            pos=arrays["ego_box_pts"],
            color=EGO_BOX_COLOR,
            width=1.8,
            connect="segments",
        )
        yield

        self.current.set_data(
            arrays["current_pts"],
            face_color=self._array_color(
                arrays,
                "current_colors",
                CURRENT_COLOR,
                expected_len=len(arrays["current_pts"]),
            ),
            edge_color=None,
            size=MARKER_SIZE,
            symbol="disc",
        )
        yield

        map_static_key = arrays.get("map_static_key")
        if map_static_key != self.map_static_key:
            for key, visual in self.map_layer_lines.items():
                style = MAP_LAYER_STYLES[key]
                visual.set_data(
                    pos=arrays.get("map_layer_pts", {}).get(key, np.empty((0, 3), dtype=np.float32)),
                    color=style["color"],
                    width=style["width"],
                    connect="segments",
                )
                yield
            self.map_lines.set_data(pos=arrays["map_pts"], color=MAP_COLOR, width=1.4, connect="segments")
            self.map_static_key = map_static_key
            yield

        self.past_lines.set_data(
            pos=arrays["past_pts"],
            color=self._array_color(
                arrays,
                "past_colors",
                PAST_COLOR,
                expected_len=len(arrays["past_pts"]),
            ),
            width=TRACK_WIDTH,
            connect="segments",
        )
        yield

        self.gt_lines.set_data(
            pos=arrays["gt_pts"],
            color=self._array_color(
                arrays,
                "gt_colors",
                GT_COLOR,
                expected_len=len(arrays["gt_pts"]),
            ),
            width=TRACK_WIDTH,
            connect="segments",
        )
        yield

        self.pred_lines.set_data(
            pos=arrays["pred_pts"],
            color=self._array_color(
                arrays,
                "pred_colors",
                PRED_COLOR,
                expected_len=len(arrays["pred_pts"]),
            ),
            width=TRACK_WIDTH,
            connect="segments",
        )
        yield

        self.cov_lines.set_data(
            pos=arrays["cov_pts"],
            color=self._array_color(
                arrays,
                "cov_colors",
                COV_COLOR,
                expected_len=len(arrays["cov_pts"]),
            ),
            width=1.5,
            connect="segments",
        )
        yield

        self.box_lines.set_data(
            pos=arrays["box_pts"],
            color=self._array_color(
                arrays,
                "box_colors",
                BOX_COLOR,
                expected_len=len(arrays["box_pts"]),
            ),
            width=1.5,
            connect="segments",
        )
        yield

        self.hover_targets = arrays["hover_targets"]
        self.camera.set_follow_center(arrays.get("camera_follow_center"))
        if reset_camera:
            if image_info is not None:
                self.camera.reset_image_camera(image_info=image_info)
            else:
                self.camera.reset()
        else:
            self.camera.apply_center()
        self.canvas.update()
        yield

    def _same_world_origin(self, world_origin):
        try:
            world_origin = np.asarray(world_origin, dtype=np.float32).reshape(-1)
        except Exception:
            return False
        if world_origin.size < 3:
            return False
        return bool(np.allclose(self.world_origin[:3], world_origin[:3], atol=1e-3, rtol=0.0))

    @staticmethod
    def _array_color(arrays, key, default, expected_len=None):
        colors = arrays.get(key)
        if colors is None:
            return default
        try:
            colors = np.asarray(colors, dtype=np.float32)
        except Exception:
            return default
        if colors.ndim != 2 or colors.shape[0] == 0 or colors.shape[1] != 4:
            return default
        if expected_len is not None and colors.shape[0] != int(expected_len):
            return default
        return colors

    def redraw_lidar(self, point_cloud, lidar_range, point_size):
        points = _preprocess_lidar(point_cloud, self.world_origin, lidar_range)
        self.lidar.set_data(
            points,
            face_color=LIDAR_COLOR,
            edge_color=None,
            size=float(point_size),
            symbol="disc",
        )

    def set_lidar_visible(self, visible):
        self.lidar.visible = bool(visible)
