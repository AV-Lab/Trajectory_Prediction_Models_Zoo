#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import numpy as np

from .vispy_support import DEFAULT_CAMERA_DISTANCE, DEFAULT_CAMERA_ELEVATION, _xy3


class CameraController:
    def __init__(self, view, canvas, canvas_size_getter):
        self.view = view
        self.canvas = canvas
        self._canvas_size = canvas_size_getter
        self.offset = np.zeros(3, dtype=float)
        self.follow_center = np.zeros(3, dtype=float)

    def _camera_center(self):
        return self.follow_center + self.offset

    def reset_offset(self):
        self.offset = np.zeros(3, dtype=float)

    def reset_follow_center(self):
        self.follow_center = np.zeros(3, dtype=float)

    def set_follow_center(self, center):
        if center is None:
            return
        center = np.asarray(center, dtype=float).reshape(-1)
        if center.size < 2 or not np.isfinite(center[:2]).all():
            return
        if center.size < 3:
            center = np.asarray([center[0], center[1], 0.0], dtype=float)
        self.follow_center = center[:3].copy()

    def reset(self):
        self.reset_offset()
        self.view.camera.center = tuple(self._camera_center())
        self.view.camera.distance = DEFAULT_CAMERA_DISTANCE
        self.view.camera.azimuth = -90.0
        self.view.camera.elevation = DEFAULT_CAMERA_ELEVATION

    def reset_image_camera(self, image_info=None, image_size=None):
        if image_info is not None:
            image_size = (float(image_info["w"]), float(image_info["h"]))
        if image_size is None:
            self.reset()
            return

        image_w, image_h = image_size
        canvas_w, canvas_h = self._canvas_size()
        view_w = max(float(canvas_w) - 520.0, 1.0)
        view_h = max(float(canvas_h), 1.0)
        fov = max(float(getattr(self.view.camera, "fov", 60.0)), 1.0)
        needed_h = max(image_h, image_w * (view_h / view_w))
        distance = needed_h / (2.0 * math.tan(math.radians(fov) / 2.0))

        self.reset_offset()
        self.reset_follow_center()
        self.view.camera.center = tuple(self._camera_center())
        self.view.camera.distance = float(distance * 1.08)
        self.view.camera.azimuth = 0.0
        self.view.camera.elevation = 90.0

    def apply_center(self):
        self.view.camera.center = tuple(self._camera_center())

    def top_view(self, image_mode=False):
        self.view.camera.elevation = 90.0
        self.view.camera.azimuth = 0.0 if image_mode else -90.0
        self.apply_center()
        self.canvas.update()

    def front_view(self):
        self.view.camera.elevation = 22.0
        self.view.camera.azimuth = -90.0
        self.apply_center()
        self.canvas.update()

    def left_view(self):
        self.view.camera.elevation = 25.0
        self.view.camera.azimuth = 180.0
        self.apply_center()
        self.canvas.update()

    def right_view(self):
        self.view.camera.elevation = 25.0
        self.view.camera.azimuth = 0.0
        self.apply_center()
        self.canvas.update()

    def rotate(self, degrees):
        self.view.camera.azimuth += float(degrees)
        self.canvas.update()

    def tilt(self, degrees):
        self.view.camera.elevation = float(
            np.clip(self.view.camera.elevation + float(degrees), 5.0, 90.0)
        )
        self.canvas.update()

    def move(self, screen_dx=0.0, screen_dy=0.0):
        distance = max(float(self.view.camera.distance), 1.0)
        step = distance * 0.06
        right, up = self.pan_axes()
        self.offset += step * (right * float(screen_dx) + up * float(screen_dy))
        self.apply_center()
        self.canvas.update()

    def orbit_drag(self, delta):
        self.view.camera.azimuth -= float(delta[0]) * 0.35
        self.view.camera.elevation += float(delta[1]) * 0.35
        self.view.camera.elevation = float(np.clip(self.view.camera.elevation, 5.0, 90.0))
        self.canvas.update()

    def pan_drag(self, delta):
        distance = max(float(self.view.camera.distance), 1.0)
        scale = distance * 0.00085
        right, up = self.pan_axes()
        self.offset -= right * float(delta[0]) * scale
        self.offset += up * float(delta[1]) * scale
        self.apply_center()
        self.canvas.update()

    def zoom_wheel(self, step):
        self.view.camera.distance *= 0.88 if float(step) > 0 else 1.14
        self.canvas.update()

    def pan_axes(self):
        yaw = math.radians(float(self.view.camera.azimuth))
        right = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=float)
        up = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=float)
        return right, up

    def manual_world_to_screen(self, point):
        point = _xy3(point)
        if point is None:
            return None

        width, height = self._canvas_size()
        if width <= 0 or height <= 0:
            return None

        camera = self.view.camera
        center = np.asarray(getattr(camera, "center", (0.0, 0.0, 0.0)), dtype=float)
        if center.shape[0] < 3:
            center = np.pad(center[:2], (0, 1), constant_values=0.0)

        rel = np.asarray(point, dtype=float)[:3] - center[:3]
        azimuth = math.radians(float(getattr(camera, "azimuth", -90.0)))
        elevation = math.radians(float(getattr(camera, "elevation", 90.0)))

        screen_right = np.asarray([math.cos(azimuth), math.sin(azimuth), 0.0], dtype=float)
        screen_up_ground = np.asarray([-math.sin(azimuth), math.cos(azimuth), 0.0], dtype=float)
        z_axis = np.asarray([0.0, 0.0, 1.0], dtype=float)

        screen_up = math.sin(elevation) * screen_up_ground + math.cos(elevation) * z_axis
        camera_forward = math.cos(elevation) * screen_up_ground - math.sin(elevation) * z_axis

        x_cam = float(np.dot(rel, screen_right))
        y_cam = float(np.dot(rel, screen_up))
        forward_offset = float(np.dot(rel, camera_forward))

        distance = max(float(getattr(camera, "distance", 160.0) or 160.0), 1.0)
        depth = max(distance + forward_offset, 1.0)
        fov = max(float(getattr(camera, "fov", 60.0) or 60.0), 1.0)
        visible_height = 2.0 * depth * math.tan(math.radians(fov) * 0.5)
        if visible_height <= 1e-6:
            return None

        scale = min(width, height) / visible_height
        screen_x = width * 0.5 + x_cam * scale
        screen_y = height * 0.5 - y_cam * scale
        if not np.isfinite([screen_x, screen_y]).all():
            return None
        return np.asarray([screen_x, screen_y], dtype=float)
