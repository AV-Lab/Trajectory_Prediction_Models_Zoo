import math
from enum import Enum

import numpy as np


STATIONARY_MIN_DISPLACEMENT = 2.0
STRAIGHT_MAX_TURN_DEG = 20.0
MILD_MAX_TURN_DEG = 60.0
UTURN_MIN_TURN_DEG = 150.0
MERGE_MIN_LATERAL_OFFSET = 2.0
MIN_POINTS = 3
HEADING_EPSILON_METERS = 0.1


class MotionPattern(str, Enum):
    STATIONARY = "stationary"
    STRAIGHT = "straight"
    TURN_LEFT_MILD = "turn_left_mild"
    TURN_LEFT_SHARP = "turn_left_sharp"
    TURN_RIGHT_MILD = "turn_right_mild"
    TURN_RIGHT_SHARP = "turn_right_sharp"
    U_TURN = "u_turn"
    MERGE_LEFT = "merge_left"
    MERGE_RIGHT = "merge_right"


class TrajectoryTagger:
    """
    Assigns a single exclusive motion-pattern label to a target agent based on
    its future trajectory. Labels: stationary, straight, turn_{left,right}_{mild,
    sharp}, u_turn, merge_{left,right}. Computed from the future path's net
    heading change and its lateral offset in the initial-heading frame.

    Coordinates are assumed metric (meters). For image-plane (pixel) data, see
    `tag_is_reliable`.
    """

    _DEFAULT_THRESHOLDS = {
        "stationary_min_displacement": STATIONARY_MIN_DISPLACEMENT,
        "straight_max_turn_deg": STRAIGHT_MAX_TURN_DEG,
        "mild_max_turn_deg": MILD_MAX_TURN_DEG,
        "uturn_min_turn_deg": UTURN_MIN_TURN_DEG,
        "merge_min_lateral_offset": MERGE_MIN_LATERAL_OFFSET,
        "min_points": MIN_POINTS,
        "heading_epsilon_meters": HEADING_EPSILON_METERS,
    }

    def __init__(self, **thresholds):
        """Store thresholds (defaults above), overridable by keyword."""
        self.thresholds = dict(thresholds)
        self._validate_parameters()
        values = {**self._DEFAULT_THRESHOLDS, **self.thresholds}
        self.stationary_min_displacement = float(values["stationary_min_displacement"])
        self.straight_max_turn_deg = float(values["straight_max_turn_deg"])
        self.mild_max_turn_deg = float(values["mild_max_turn_deg"])
        self.uturn_min_turn_deg = float(values["uturn_min_turn_deg"])
        self.merge_min_lateral_offset = float(values["merge_min_lateral_offset"])
        self.min_points = int(values["min_points"])
        self.heading_epsilon_meters = float(values["heading_epsilon_meters"])

    def _validate_parameters(self):
        """Validate configured trajectory-tagging thresholds.

        Args:
            None.

        Returns:
            None.
        """
        unknown = sorted(
            set(self.thresholds) - set(self._DEFAULT_THRESHOLDS)
        )
        if unknown:
            raise TypeError(
                f"Unknown TrajectoryTagger threshold(s): {unknown}"
            )

    def tag_trajectory(self, future_traj) -> str:
        """
        Return the motion-pattern label for one future trajectory.

        Args:
            future_traj (Sequence[Sequence[float]]): future [x, y] points (meters).

        Returns:
            str: one MotionPattern value.
        """
        points = self._as_xy_array(future_traj)
        if len(points) < self.min_points:
            return MotionPattern.STATIONARY.value

        net_displacement = float(np.linalg.norm(points[-1] - points[0]))
        if net_displacement < self.stationary_min_displacement:
            return MotionPattern.STATIONARY.value

        initial_heading = self._initial_heading(points)
        final_heading = self._final_heading(points)
        net_turn_deg = self._wrap_degrees(math.degrees(final_heading - initial_heading))

        lateral_offset = self._lateral_offset(points, initial_heading)

        abs_turn = abs(net_turn_deg)
        turning_left = net_turn_deg > 0.0

        if abs_turn >= self.uturn_min_turn_deg:
            return MotionPattern.U_TURN.value
        if abs_turn > self.mild_max_turn_deg:
            return (
                MotionPattern.TURN_LEFT_SHARP.value
                if turning_left
                else MotionPattern.TURN_RIGHT_SHARP.value
            )
        if abs_turn >= self.straight_max_turn_deg:
            return (
                MotionPattern.TURN_LEFT_MILD.value
                if turning_left
                else MotionPattern.TURN_RIGHT_MILD.value
            )
        if abs(lateral_offset) >= self.merge_min_lateral_offset:
            return MotionPattern.MERGE_LEFT.value if lateral_offset > 0.0 else MotionPattern.MERGE_RIGHT.value
        return MotionPattern.STRAIGHT.value

    def tag_object(self, obj) -> str | None:
        """
        Convenience: tag a windowed object dict (as produced by the datasets).
        Reads obj["future_traj"]. Returns None if the object is not a target
        agent (obj.get("target_agent") is False) -- only targets get motion tags.

        Args:
            obj (dict): a windowed object with "future_traj" and "target_agent".

        Returns:
            str or None: the motion-pattern label, or None for non-targets.
        """
        if obj.get("target_agent") is False:
            return None
        return self.tag_trajectory(obj["future_traj"])

    @staticmethod
    def tag_is_reliable(sample_or_map_frame) -> bool:
        """
        Return False when tagging would be unreliable, specifically for
        image-plane/pixel data where metric lateral thresholds do not apply.

        Args:
            sample_or_map_frame (dict or str): sample metadata, map frame, dataset
                name, or coordinate-frame string.

        Returns:
            bool: False for image/pixel/EMT-like frames, True otherwise.
        """
        text = TrajectoryTagger._frame_text(sample_or_map_frame)
        unreliable_tokens = ("pixel", "image", "camera", "emt")
        return not any(token in text for token in unreliable_tokens)

    @staticmethod
    def _as_xy_array(future_traj) -> np.ndarray:
        points = np.asarray(future_traj, dtype=float)
        if points.size == 0:
            return np.empty((0, 2), dtype=float)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("future_traj must be a sequence of [x, y] points.")

        xy = points[:, :2].copy()
        if not np.isfinite(xy).all():
            raise ValueError("future_traj contains non-finite coordinates.")
        return xy

    def _initial_heading(self, points: np.ndarray) -> float:
        origin = points[0]
        for point in points[1:]:
            delta = point - origin
            if np.linalg.norm(delta) >= self.heading_epsilon_meters:
                return math.atan2(float(delta[1]), float(delta[0]))
        return 0.0

    def _final_heading(self, points: np.ndarray) -> float:
        end = points[-1]
        for point in points[-2::-1]:
            delta = end - point
            if np.linalg.norm(delta) >= self.heading_epsilon_meters:
                return math.atan2(float(delta[1]), float(delta[0]))
        return 0.0

    @staticmethod
    def _lateral_offset(points: np.ndarray, initial_heading: float) -> float:
        translated_last = points[-1] - points[0]
        sin_h = math.sin(initial_heading)
        cos_h = math.cos(initial_heading)
        return float(-sin_h * translated_last[0] + cos_h * translated_last[1])

    @staticmethod
    def _wrap_degrees(angle_deg: float) -> float:
        wrapped = (angle_deg + 180.0) % 360.0 - 180.0
        if wrapped <= -180.0:
            return 180.0
        return wrapped

    @staticmethod
    def _frame_text(sample_or_map_frame) -> str:
        if isinstance(sample_or_map_frame, str):
            return sample_or_map_frame.lower()
        if not isinstance(sample_or_map_frame, dict):
            return ""

        values = []
        for key in ("coordinate_frame", "frame", "dataset", "dataset_name", "source"):
            value = sample_or_map_frame.get(key)
            if value is not None:
                values.append(str(value))

        map_data = sample_or_map_frame.get("map_data")
        if isinstance(map_data, dict):
            value = map_data.get("coordinate_frame")
            if value is not None:
                values.append(str(value))

        return " ".join(values).lower()
