#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import textwrap

import numpy as np

from .vispy_utils import (
    BUTTON_COLOR,
    BUTTON_DISABLED_COLOR,
    BUTTON_HOVER_COLOR,
    BUTTON_PRESSED_COLOR,
    Control,
    DROPDOWN_VISIBLE_ITEMS,
    HOVER_RADIUS_PX,
    MAX_HOVER_LINES,
    PANEL_COLOR,
    TEXT_COLOR,
    _fmt,
    _fmt_int,
    _short,
)


class OverlayController:
    LEFT_WIDTH = 260
    RIGHT_WIDTH = 380
    PANEL_ORDER = 1000
    CONTROL_ORDER = 1010
    TEXT_ORDER = 1020
    HOVER_ORDER = 1040
    BUSY_ORDER = 1090
    CHECKED_BUTTON_COLOR = (0.68, 0.68, 0.68, 1.0)
    CHECKED_BUTTON_HOVER_COLOR = (0.78, 0.78, 0.78, 1.0)
    CHECKED_BUTTON_DISABLED_COLOR = (0.62, 0.62, 0.62, 0.88)
    SECTION_TOP_MARGIN = 26
    SECTION_LABEL_TO_CONTENT_GAP = 18

    def __init__(self, owner, scene, canvas):
        self.owner = owner
        self.scene = scene
        self.canvas = canvas
        self.controls = []
        self.control_visuals = []
        self.label_visuals = []
        self.control_text = None
        self.control_pool_index = 0
        self.label_pool_index = 0
        self.sliders = {}
        self.slider_visuals = {}
        self.active_slider_key = None
        self.pressed_control_key = None
        self.hovered_control_key = None
        self.last_pointer_pos = None
        self.dropdown_open = False
        self.dropdown_start = 0
        self.status_message = ""
        self.hover_text_lines = []
        self.left_text = None
        self.right_text = None
        self.status_line = None
        self.busy_veil = None
        self.busy_box = None
        self.busy_text = None
        self._control_text_state = None
        self._build_visuals()

    def _configure_overlay_visual(self, visual, order):
        visual.order = order
        try:
            visual.set_gl_state("translucent", depth_test=False)
        except Exception:
            try:
                visual.set_gl_state(depth_test=False)
            except Exception:
                pass
        return visual

    def _build_visuals(self):
        self.left_panel = self.scene.visuals.Rectangle(
            center=(130, 470),
            width=self.LEFT_WIDTH,
            height=940,
            color=PANEL_COLOR,
            border_color=None,
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.left_panel, self.PANEL_ORDER)
        self.right_panel = self.scene.visuals.Rectangle(
            center=(1490, 470),
            width=self.RIGHT_WIDTH,
            height=940,
            color=PANEL_COLOR,
            border_color=None,
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.right_panel, self.PANEL_ORDER)
        self.control_visuals = []
        self.control_text = self.scene.visuals.Text(
            [],
            color=TEXT_COLOR,
            font_size=9,
            anchor_x="center",
            anchor_y="center",
            pos=[(0, 0)],
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.control_text, self.TEXT_ORDER)
        self.control_text.color = TEXT_COLOR
        self.control_text.visible = False
        self.left_text = self.scene.visuals.Text(
            [],
            color=TEXT_COLOR,
            font_size=9,
            anchor_x="left",
            anchor_y="center",
            pos=[(0, 0)],
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.left_text, self.TEXT_ORDER)
        self.left_text.visible = False
        self.right_text = self.scene.visuals.Text(
            [],
            color=TEXT_COLOR,
            font_size=9,
            anchor_x="left",
            anchor_y="center",
            pos=[(0, 0)],
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.right_text, self.TEXT_ORDER)
        self.right_text.visible = False
        self.status_line = self.scene.visuals.Text(
            "",
            color=TEXT_COLOR,
            font_size=9,
            anchor_x="left",
            anchor_y="top",
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.status_line, self.TEXT_ORDER)
        self.status_line.visible = False
        self.hover_box = self.scene.visuals.Rectangle(
            center=(0, 0),
            width=150,
            height=58,
            color=(1.0, 1.0, 1.0, 0.94),
            border_color=(0.82, 0.82, 0.82, 1.0),
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.hover_box, self.HOVER_ORDER)
        self.hover_text_lines = []
        self.busy_veil = self.scene.visuals.Rectangle(
            center=(0, 0),
            width=1,
            height=1,
            color=(0.0, 0.0, 0.0, 0.36),
            border_color=None,
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.busy_veil, self.BUSY_ORDER)
        self.busy_box = self.scene.visuals.Rectangle(
            center=(0, 0),
            width=320,
            height=76,
            color=(0.08, 0.08, 0.08, 0.94),
            border_color=(0.72, 0.72, 0.72, 0.95),
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.busy_box, self.BUSY_ORDER + 1)
        self.busy_text = self.scene.visuals.Text(
            "",
            color=TEXT_COLOR,
            font_size=12,
            bold=True,
            anchor_x="center",
            anchor_y="center",
            parent=self.canvas.scene,
        )
        self._configure_overlay_visual(self.busy_text, self.BUSY_ORDER + 2)
        self.hide_hover()
        self._hide_busy_overlay()

    def layout(self):
        if self.owner.closed:
            return
        width, height = self.owner.canvas_size()

        self.left_panel.center = (self.LEFT_WIDTH / 2.0, height / 2.0)
        self.left_panel.width = self.LEFT_WIDTH
        self.left_panel.height = height
        self.right_panel.center = (width - self.RIGHT_WIDTH / 2.0, height / 2.0)
        self.right_panel.width = self.RIGHT_WIDTH
        self.right_panel.height = height
        self._clear_control_visuals()
        self._clear_label_visuals()
        self._clear_slider_visuals()
        self.controls = []
        self.sliders = {}

        y = 42
        self._add_control(
            "scenario_box",
            self._scenario_dropdown_label(),
            10,
            y,
            230,
            32,
            self.owner.toggle_dropdown,
        )
        y += 38

        if self.dropdown_open:
            y = self._add_dropdown_options(y)
            y += 8

        self._add_control("inspect", "Inspect", 10, y, 230, 34, self.owner.inspect_selected)
        y += 54
        self._add_control(
            "context",
            "All context agents",
            10,
            y,
            230,
            30,
            self.owner.toggle_context_agents,
            checked=self.owner.show_context_agents,
            is_set=lambda: self.owner.show_context_agents,
        )
        y += 44
        self._add_control(
            "uncertainty",
            "Uncertainty",
            10,
            y,
            230,
            30,
            self.owner.toggle_uncertainty,
            checked=self.owner.show_uncertainty,
            is_set=lambda: self.owner.show_uncertainty,
        )
        y += 44
        y = self._add_filter_sections(y)
        y += 10
        self._add_control("play", self.owner.play_label(), 10, y, 230, 34, self.owner.toggle_playback)
        y += 36
        self._add_control("prev_frame", "Prev Frame", 10, y, 110, 30, self.owner.prev_frame)
        self._add_control("next_frame", "Next Frame", 130, y, 110, 30, self.owner.next_frame)
        y += 56
        self._add_control("top", "Top", 10, y, 110, 30, self.owner.top_view)
        self._add_control("front", "Front", 130, y, 110, 30, self.owner.front_view)
        y += 34
        self._add_control("left", "Left", 10, y, 110, 30, self.owner.left_view)
        self._add_control("right", "Right", 130, y, 110, 30, self.owner.right_view)
        if self.owner.uses_lidar_controls():
            y += 48
            self._add_slider("point_size", "Point size", 10, y, 230, 2.0, 5.0)
            y += 36
            self._add_slider("lidar_range", "Lidar radius", 10, y, 230, 20.0, 200.0)

        pad_x = self.LEFT_WIDTH + 18
        pad_y = 20
        self._add_control("move_f", "F", pad_x + 45, pad_y + 26, 32, 32, lambda: self.owner.move_view(0.0, 1.0))
        self._add_control("move_l", "L", pad_x + 10, pad_y + 62, 32, 32, lambda: self.owner.move_view(-1.0, 0.0))
        self._add_control("move_r", "R", pad_x + 80, pad_y + 62, 32, 32, lambda: self.owner.move_view(1.0, 0.0))
        self._add_control("move_b", "B", pad_x + 45, pad_y + 98, 32, 32, lambda: self.owner.move_view(0.0, -1.0))
        self._add_control("rot_u", "^", pad_x + 170, pad_y + 26, 32, 32, lambda: self.owner.tilt_view(5.0))
        self._add_control("rot_l", "<", pad_x + 135, pad_y + 62, 32, 32, lambda: self.owner.rotate_view(-15.0))
        self._add_control("rot_r", ">", pad_x + 205, pad_y + 62, 32, 32, lambda: self.owner.rotate_view(15.0))
        self._add_control("rot_d", "v", pad_x + 170, pad_y + 98, 32, 32, lambda: self.owner.tilt_view(-5.0))

        self._refresh_hovered_control_from_pointer()
        self.update_control_states()
        self.layout_text_lines()
        self._layout_busy_overlay()
        self.canvas.update()

    def update(self, status=None):
        if self.owner.closed:
            return
        self.status_message = str(status or "")
        self.update_control_states()
        self.layout_text_lines()
        self._layout_busy_overlay()
        self.canvas.update()

    def close_dropdown(self):
        if not self.dropdown_open:
            return
        self.dropdown_open = False
        self.layout()

    def scroll_dropdown(self, step):
        direction = -1 if float(step) > 0 else 1
        total = len(self.owner.scenario_ids)
        visible = min(DROPDOWN_VISIBLE_ITEMS, total)
        max_start = max(0, total - visible)
        self.dropdown_start = max(0, min(max_start, self.dropdown_start + direction))
        self.layout()

    def control_at(self, pos):
        x, y = float(pos[0]), float(pos[1])
        for control in reversed(self.controls):
            rx, ry, rw, rh = control.rect
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return control
        return None

    def slider_at(self, pos):
        x, y = float(pos[0]), float(pos[1])
        for key, slider in self.sliders.items():
            rx, ry, rw, rh = slider["rect"]
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return key
        return None

    def press_control(self, control):
        self.pressed_control_key = control.key
        self.update_control_states()
        self.canvas.update()

    def set_hovered_control_at(self, pos):
        self.last_pointer_pos = np.asarray(pos, dtype=float)
        control = self.control_at(self.last_pointer_pos)
        key = control.key if control is not None and control.enabled else None
        self._set_hovered_control_key(key)
        return control

    def set_hovered_control(self, control, update=True):
        key = control.key if control is not None and control.enabled else None
        if update:
            self._set_hovered_control_key(key)
        else:
            self.hovered_control_key = key

    def _refresh_hovered_control_from_pointer(self):
        if self.last_pointer_pos is None:
            self.hovered_control_key = None
            return
        control = self.control_at(self.last_pointer_pos)
        self.hovered_control_key = control.key if control is not None and control.enabled else None

    def _set_hovered_control_key(self, key):
        if key == self.hovered_control_key:
            return
        previous_key = self.hovered_control_key
        self.hovered_control_key = key
        for control in self.controls:
            if control.key == previous_key or control.key == key:
                self._apply_control_color(control)
        self.canvas.update()

    def release_control(self):
        self.active_slider_key = None
        if self.pressed_control_key is None:
            return
        self.pressed_control_key = None
        self.update_control_states()
        self.canvas.update()

    def set_slider_from_pos(self, key, pos):
        slider = self.sliders.get(key)
        if slider is None:
            return
        x, _, w, _ = slider["rect"]
        x0 = x + 6.0
        x1 = x + w - 6.0
        ratio = float(np.clip((float(pos[0]) - x0) / max(x1 - x0, 1e-6), 0.0, 1.0))
        value = slider["min"] + ratio * (slider["max"] - slider["min"])
        if key == "point_size":
            self.owner.point_size = round(float(value), 1)
        elif key == "lidar_range":
            self.owner.lidar_range = round(float(value) / 5.0) * 5.0
        self._layout_slider(key)
        self.layout_text_lines()
        self.owner.redraw_lidar_for_slider()
        self.canvas.update()

    def update_hover(self, mouse_pos, hover_targets, projector):
        target = None
        best = float("inf")
        for candidate in hover_targets:
            for screen in projector(candidate["point"]):
                dist = float(np.linalg.norm(screen - mouse_pos))
                if dist < best:
                    best = dist
                    target = candidate
        if target is None or best > HOVER_RADIUS_PX:
            self.hide_hover()
            return
        self.show_hover(target, mouse_pos)

    def show_hover(self, target, mouse_pos):
        lines = [line for line in str(target["text"]).splitlines() if line][:MAX_HOVER_LINES]
        if not lines:
            self.hide_hover()
            return
        self._ensure_hover_text_pool(len(lines))
        x = float(mouse_pos[0]) + 12
        y = float(mouse_pos[1]) + 12
        width, height = self.owner.canvas_size()
        box_w = 190
        box_h = 24 + 16 * len(lines)
        if x + box_w > width - 8:
            x = float(mouse_pos[0]) - box_w - 12
        if y + box_h > height - 8:
            y = float(mouse_pos[1]) - box_h - 12
        x = max(8, min(width - box_w - 8, x))
        y = max(8, min(height - box_h - 8, y))
        self.hover_box.center = (x + box_w / 2.0, y + box_h / 2.0)
        self.hover_box.width = box_w
        self.hover_box.height = box_h
        self.hover_box.visible = True
        for idx, visual in enumerate(self.hover_text_lines):
            if idx < len(lines):
                visual.text = lines[idx]
                visual.pos = (x + 10, y + 13 + idx * 16)
                visual.visible = True
            else:
                visual.text = ""
                visual.visible = False
        self.canvas.update()

    def hide_hover(self):
        self.hover_box.visible = False
        for visual in self.hover_text_lines:
            visual.visible = False

    def _scenario_dropdown_label(self):
        if self.owner.is_dataset_loading():
            return "Loading scenarios..."
        if getattr(self.owner.inspector, "loading_error", None) and not self.owner.scenario_ids:
            return "Load failed"
        total = len(self.owner.scenario_ids)
        scenario = self.owner.selected_scenario or "n/a"
        return f"{self.owner.scenario_idx + 1 if total else 0}/{total}  {_short(scenario, 21)}  v"

    def _add_dropdown_options(self, y):
        total = len(self.owner.scenario_ids)
        if total == 0:
            return y

        visible = min(DROPDOWN_VISIBLE_ITEMS, total)
        self.dropdown_start = max(0, min(self.dropdown_start, max(0, total - visible)))

        for row, scenario_idx in enumerate(range(self.dropdown_start, self.dropdown_start + visible)):
            checked = scenario_idx == self.owner.scenario_idx
            self._add_control(
                f"scenario_option_{scenario_idx}",
                _short(self.owner.scenario_ids[scenario_idx], 28),
                10,
                y + row * 28,
                230,
                27,
                lambda scenario_idx=scenario_idx: self.owner.select_scenario_from_dropdown(scenario_idx),
                checked=checked,
                is_set=lambda scenario_idx=scenario_idx: scenario_idx == self.owner.scenario_idx,
            )

        if total > visible:
            hint = f"{self.dropdown_start + 1}-{self.dropdown_start + visible} of {total}  wheel to scroll"
            self._add_control("scenario_scroll_hint", hint, 10, y + visible * 28, 230, 22, lambda: None)
            return y + visible * 28 + 22

        return y + visible * 28

    def _add_filter_sections(self, y):
        filters_ready = self._filters_ready
        y = self._add_section_label("Categories", y)
        self._add_control(
            "category_filter_all",
            "All",
            10,
            y,
            52,
            24,
            lambda: self.owner.toggle_category_filter("all"),
            checked=filters_ready() and self.owner.is_category_filter_checked("all"),
            is_set=lambda: filters_ready() and self.owner.is_category_filter_checked("all"),
        )
        self._add_control(
            "category_filter_vehicle",
            "vehicle",
            68,
            y,
            86,
            24,
            lambda: self.owner.toggle_category_filter("vehicle"),
            checked=filters_ready() and self.owner.is_category_filter_checked("vehicle"),
            is_set=lambda: filters_ready() and self.owner.is_category_filter_checked("vehicle"),
        )
        self._add_control(
            "category_filter_vru",
            "VRU",
            160,
            y,
            80,
            24,
            lambda: self.owner.toggle_category_filter("vru"),
            checked=filters_ready() and self.owner.is_category_filter_checked("vru"),
            is_set=lambda: filters_ready() and self.owner.is_category_filter_checked("vru"),
        )
        y += 28
        self._add_control(
            "category_filter_motorcyclist",
            "motorcyclist",
            10,
            y,
            230,
            24,
            lambda: self.owner.toggle_category_filter("motorcyclist"),
            checked=filters_ready() and self.owner.is_category_filter_checked("motorcyclist"),
            is_set=lambda: filters_ready() and self.owner.is_category_filter_checked("motorcyclist"),
        )
        y += 28

        y = self._add_section_label("Trajectory", y)
        buttons = [("all", "All"), *self.owner.trajectory_filter_options()]
        for index, (key, label) in enumerate(buttons):
            row = index // 2
            col = index % 2
            x = 10 + col * 116
            self._add_control(
                f"trajectory_filter_{key}",
                label,
                x,
                y + row * 26,
                110,
                24,
                lambda key=key: self.owner.toggle_trajectory_filter(key),
                checked=filters_ready() and self.owner.is_trajectory_filter_checked(key),
                is_set=lambda key=key: filters_ready() and self.owner.is_trajectory_filter_checked(key),
            )
        return y + ((len(buttons) + 1) // 2) * 26

    def _add_section_label(self, label, y):
        y += self.SECTION_TOP_MARGIN
        self._add_label(label, 10, y)
        return y + self.SECTION_LABEL_TO_CONTENT_GAP

    def _filters_ready(self):
        return bool(self.owner.selected_scenario) and not self.owner.is_dataset_loading()

    def _add_control(self, key, label, x, y, w, h, callback, checked=False, is_set=None):
        self._ensure_control_visual(self.control_pool_index + 1)
        rect = self.control_visuals[self.control_pool_index]
        self.control_pool_index += 1

        color = self.CHECKED_BUTTON_COLOR if checked else BUTTON_COLOR
        rect.center = (x + w / 2.0, y + h / 2.0)
        rect.width = w
        rect.height = h
        rect.color = color
        rect.update()
        rect.visible = True
        self.controls.append(Control(key, label, (x, y, w, h), callback, True, checked, rect, None, is_set))

    def _add_label(self, label, x, y):
        self._ensure_label_visual(self.label_pool_index + 1)
        visual = self.label_visuals[self.label_pool_index]
        self.label_pool_index += 1
        visual.text = str(label)
        visual.pos = (float(x), float(y))
        visual.visible = True

    def _add_slider(self, key, label, x, y, w, min_value, max_value):
        value = self._slider_value(key)
        self.sliders[key] = {
            "label": label,
            "rect": (float(x), float(y), float(w), 30.0),
            "min": float(min_value),
            "max": float(max_value),
        }
        visuals = self._slider_visuals_for(key)
        visuals["label"].visible = True
        visuals["track"].visible = True
        visuals["fill"].visible = True
        visuals["knob"].visible = True
        self._layout_slider(key, value)

    def _slider_visuals_for(self, key):
        visuals = self.slider_visuals.get(key)
        if visuals is not None:
            return visuals
        visuals = {
            "label": self.scene.visuals.Text(
                "",
                color=TEXT_COLOR,
                font_size=9,
                anchor_x="left",
                anchor_y="top",
                parent=self.canvas.scene,
            ),
            "track": self.scene.visuals.Line(parent=self.canvas.scene, method="gl"),
            "fill": self.scene.visuals.Line(parent=self.canvas.scene, method="gl"),
            "knob": self.scene.visuals.Rectangle(
                center=(0, 0),
                width=12,
                height=16,
                color=BUTTON_COLOR,
                border_color=(0.70, 0.70, 0.70, 1.0),
                parent=self.canvas.scene,
            ),
        }
        self._configure_overlay_visual(visuals["label"], self.TEXT_ORDER)
        self._configure_overlay_visual(visuals["track"], self.CONTROL_ORDER)
        self._configure_overlay_visual(visuals["fill"], self.CONTROL_ORDER + 1)
        self._configure_overlay_visual(visuals["knob"], self.CONTROL_ORDER + 2)
        self.slider_visuals[key] = visuals
        return visuals

    def _clear_slider_visuals(self):
        for visuals in self.slider_visuals.values():
            for visual in visuals.values():
                visual.visible = False

    def _layout_slider(self, key, value=None):
        slider = self.sliders.get(key)
        visuals = self.slider_visuals.get(key)
        if slider is None or visuals is None:
            return
        if value is None:
            value = self._slider_value(key)
        x, y, w, _ = slider["rect"]
        min_value = slider["min"]
        max_value = slider["max"]
        denom = max(max_value - min_value, 1e-6)
        ratio = float(np.clip((float(value) - min_value) / denom, 0.0, 1.0))
        x0 = x + 6.0
        x1 = x + w - 6.0
        knob_x = x0 + ratio * (x1 - x0)
        track_y = y + 18.0

        visuals["label"].text = self._slider_label(key)
        visuals["label"].pos = (x, y)
        visuals["track"].set_data(
            pos=np.asarray([[x0, track_y], [x1, track_y]], dtype=np.float32),
            color=(0.48, 0.48, 0.48, 0.95),
            width=4.0,
        )
        visuals["fill"].set_data(
            pos=np.asarray([[x0, track_y], [knob_x, track_y]], dtype=np.float32),
            color=(0.78, 0.78, 0.78, 1.0),
            width=4.0,
        )
        visuals["knob"].center = (knob_x, track_y)

    def _slider_value(self, key):
        if key == "point_size":
            return float(self.owner.point_size)
        if key == "lidar_range":
            return float(self.owner.lidar_range)
        return 0.0

    def _slider_label(self, key):
        if key == "point_size":
            return f"Point size: {float(self.owner.point_size):.1f}"
        if key == "lidar_range":
            return f"Lidar radius: {float(self.owner.lidar_range):.0f} m"
        return str(key)

    def _clear_control_visuals(self):
        self.control_pool_index = 0
        for rect in self.control_visuals:
            rect.visible = False
        if self.control_text is not None:
            self.control_text.visible = False

    def _clear_label_visuals(self):
        self.label_pool_index = 0
        for visual in self.label_visuals:
            visual.visible = False

    def _ensure_control_visual(self, count):
        while len(self.control_visuals) < int(count):
            rect = self.scene.visuals.Rectangle(
                center=(0, 0),
                width=1,
                height=1,
                color=BUTTON_COLOR,
                border_color=(0.58, 0.58, 0.58, 0.9),
                parent=self.canvas.scene,
            )
            self._configure_overlay_visual(rect, self.CONTROL_ORDER)
            rect.visible = False
            self.control_visuals.append(rect)

    def _ensure_label_visual(self, count):
        while len(self.label_visuals) < int(count):
            text = self.scene.visuals.Text(
                "",
                color=TEXT_COLOR,
                font_size=9,
                bold=True,
                anchor_x="left",
                anchor_y="top",
                parent=self.canvas.scene,
            )
            self._configure_overlay_visual(text, self.TEXT_ORDER)
            text.visible = False
            self.label_visuals.append(text)

    def _refresh_control_text(self):
        if self.control_text is None:
            return
        if not self.controls:
            self.control_text.text = []
            self.control_text.visible = False
            return
        labels = []
        positions = []
        for control in self.controls:
            rx, ry, rw, rh = control.rect
            labels.append(str(control.label))
            positions.append((rx + rw / 2.0, ry + rh / 2.0))
        state = (tuple(labels), tuple(positions))
        if state == self._control_text_state and self.control_text.visible:
            return
        self._control_text_state = state
        self.control_text.text = labels
        self.control_text.pos = positions
        self.control_text.color = TEXT_COLOR
        self.control_text.visible = True

    def layout_text_lines(self):
        width, _ = self.owner.canvas_size()
        right_x = width - 368
        self._set_batched_text_lines(self.left_text, self._left_panel_lines(), x=10, y=18, line_height=16)
        self._set_batched_text_lines(self.right_text, self._right_panel_lines(), x=right_x, y=18, line_height=16)
        self._layout_status_line()

    def _layout_status_line(self):
        if self.status_line is None:
            return
        if self.status_message == "Rendering..." and self.owner.busy:
            self.status_line.text = ""
            self.status_line.visible = False
            return
        if self.status_message and not self.owner.should_show_busy_overlay():
            self.status_line.text = self.status_message
            self.status_line.pos = (10, 184)
            self.status_line.visible = True
        else:
            self.status_line.text = ""
            self.status_line.visible = False

    def _ensure_hover_text_pool(self, count):
        while len(self.hover_text_lines) < int(count):
            text = self.scene.visuals.Text(
                "",
                color=(0.03, 0.03, 0.03, 1.0),
                font_size=9,
                anchor_x="left",
                anchor_y="top",
                pos=(0, 0),
                parent=self.canvas.scene,
            )
            self._configure_overlay_visual(text, self.HOVER_ORDER + 1)
            text.visible = False
            self.hover_text_lines.append(text)

    def _set_batched_text_lines(self, visual, lines, x, y, line_height):
        if visual is None:
            return
        lines = [str(line) for line in list(lines)]
        if not lines:
            visual.text = []
            visual.visible = False
            return
        visual.text = lines
        visual.pos = [(x, y + idx * line_height) for idx in range(len(lines))]
        visual.visible = True

    def update_control_states(self):
        has_video = self.owner.video_loaded
        is_loading = self.owner.is_dataset_loading()
        is_blocked = self.owner.is_interaction_blocked()
        has_scenarios = bool(self.owner.scenario_ids)
        filters_ready = self._filters_ready()
        can_step = has_video and not self.owner.is_playing and not self.owner.playback_finished and not is_blocked
        can_navigate = has_video and not is_blocked

        for control in self.controls:
            control.checked = control.is_set()
            control.enabled = True
            if is_blocked or is_loading:
                control.enabled = False
                continue
            if control.key == "inspect":
                control.enabled = has_scenarios
            if control.key == "scenario_box" or control.key.startswith("scenario_option_"):
                control.enabled = has_scenarios
            if control.key == "play":
                control.enabled = has_video
            if control.key == "context":
                control.enabled = has_video
            if control.key.startswith("category_filter_") or control.key.startswith("trajectory_filter_"):
                control.enabled = filters_ready
            if control.key in {"prev_frame", "next_frame"}:
                control.enabled = can_step
            if control.key in {
                "top",
                "front",
                "left",
                "right",
                "move_f",
                "move_l",
                "move_r",
                "move_b",
                "rot_u",
                "rot_l",
                "rot_r",
                "rot_d",
            }:
                control.enabled = can_navigate
            if control.key == "play":
                control.label = self.owner.play_label()

        if self.last_pointer_pos is not None:
            hovered = self.control_at(self.last_pointer_pos)
            self.hovered_control_key = hovered.key if hovered is not None and hovered.enabled else None
        else:
            self.hovered_control_key = None

        for control in self.controls:
            self._apply_control_color(control)
        self._refresh_control_text()

    def _apply_control_color(self, control):
        color = BUTTON_COLOR if control.enabled else BUTTON_DISABLED_COLOR
        if control.checked:
            color = self.CHECKED_BUTTON_COLOR if control.enabled else self.CHECKED_BUTTON_DISABLED_COLOR
        if control.enabled and control.key == self.hovered_control_key:
            color = self.CHECKED_BUTTON_HOVER_COLOR if control.checked else BUTTON_HOVER_COLOR
        if control.enabled and control.key == self.pressed_control_key and not control.checked:
            color = BUTTON_PRESSED_COLOR
        control.rect_visual.color = color
        control.rect_visual.update()

    def _layout_busy_overlay(self):
        if self.busy_veil is None or self.busy_box is None or self.busy_text is None:
            return
        if not self.owner.should_show_busy_overlay():
            self._hide_busy_overlay()
            return

        width, height = self.owner.canvas_size()
        center = (width / 2.0, height / 2.0)
        self.busy_veil.center = center
        self.busy_veil.width = width
        self.busy_veil.height = height
        self.busy_veil.visible = True
        self.busy_box.center = center
        self.busy_box.width = 320
        self.busy_box.height = 76
        self.busy_box.visible = True
        self.busy_text.text = self.status_message or self.owner.loading_status_text() or "Rendering..."
        self.busy_text.pos = center
        self.busy_text.visible = True

    def _hide_busy_overlay(self):
        for visual in (self.busy_veil, self.busy_box, self.busy_text):
            if visual is not None:
                visual.visible = False

    def _left_panel_lines(self):
        return ["Scenario"]

    def _right_panel_lines(self):
        frame_total = max(0, len(self.owner.scenario_indices()) - 1)
        return self._format_stats(self.owner.last_stats, frame_total).splitlines()

    def _format_stats(self, stats, frame_total):
        stats = stats or {}
        worst = stats.get("worst") or {}
        lines = [
            "Statistics",
            "",
            f"scenario: {_short(stats.get('scenario_id') or self.owner.selected_scenario, 34)}",
            f"frame: {self.owner.frame_offset} / {frame_total}",
            f"objects: {stats.get('num_objects', 'n/a')}",
        ]
        mean_ade = stats.get("mean_ade")
        mean_fde = stats.get("mean_fde")
        if mean_ade is not None or mean_fde is not None:
            lines.append("")
            if mean_ade is not None:
                lines.append(f"mean ADE: {_fmt(mean_ade)}")
            if mean_fde is not None:
                lines.append(f"mean FDE: {_fmt(mean_fde)}")

        if any(worst.get(key) is not None for key in ("track_id", "ade", "fde")):
            lines.extend(["", "Worst object"])
            if worst.get("track_id") is not None:
                lines.append(f"track: {_short(worst['track_id'], 34)}")
            if worst.get("ade") is not None:
                lines.append(f"ADE: {_fmt(worst['ade'])}")
            if worst.get("fde") is not None:
                lines.append(f"FDE: {_fmt(worst['fde'])}")

        message = stats.get("message")
        if message:
            lines.append("")
            lines.extend(textwrap.wrap(str(message), width=45) or [str(message)])
        return "\n".join(lines)
