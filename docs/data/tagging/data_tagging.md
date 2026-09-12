# Trajectory Tagging

Trajectory tagging assigns one motion-pattern label to a trajectory. The GUI
uses these labels during dataset exploration; evaluation uses them to report
accuracy by motion type. Canonical samples, training and dataloading are unchanged.

`DatasetExplorer` tags past history + current position + future for each object
with a current position. Evaluation instead tags current position + valid
ground-truth future within the evaluated prediction horizon, excluding history,
predictions and padding.

## Evaluation output

Existing `evaluate.py` commands automatically add `by_motion_type` and
`by_category[category]["by_motion_type"]` to `metrics.json`. Each group contains
`num_tracks`, ADE, FDE and the existing hit-rate/multimodal accuracy metrics.
These reuse the same per-track errors and mode selection as the overall metrics;
overall, category and raw-class results are unchanged. Calibration is not grouped
by motion type.

Only evaluated targets with valid future points contribute. Missing current
positions or fewer than three points (including current) produce `unclassified`,
without excluding those targets from accuracy metrics. Partial futures use only
their available points. SDD and converted EMT use pixels and are reported as
`unclassified`, since the tagger's metre thresholds do not apply.

`motion_tagging` records the input definition, coordinate unit and effective
thresholds. These are heuristic motion labels, not clustering IDs. Compare runs
with the same test set, horizon and tagging settings.

## Algorithm

The tagger first converts the input to finite `[x, y]` points. It then measures
three properties:

1. **Net displacement** is the Euclidean distance from the first point to the
   last point.
2. **Heading change** is the signed difference between the final and initial
   movement directions, wrapped to `(-180°, 180°]`.
3. **Lateral offset** is the final displacement measured perpendicular to the
   initial heading. A positive value is left and a negative value is right.

Initial heading uses the first point at least 0.1 metres from the start. Final
heading uses the last point at least 0.1 metres before the end. This avoids
estimating heading from duplicate or nearly identical points.

The criteria are evaluated in this order:

| Priority | Criterion | Label |
| ---: | --- | --- |
| 1 | Fewer than 3 points | `stationary` |
| 2 | Net displacement below 2 m | `stationary` |
| 3 | Absolute heading change at least 150° | `u_turn` |
| 4 | Absolute heading change above 60° | `turn_left_sharp` or `turn_right_sharp` |
| 5 | Absolute heading change from 20° through 60° | `turn_left_mild` or `turn_right_mild` |
| 6 | Heading change below 20° and absolute lateral offset at least 2 m | `merge_left` or `merge_right` |
| 7 | None of the above | `straight` |

Turn direction comes from the sign of the wrapped heading change. Merge
direction comes from the sign of the lateral offset.

The stationary rule uses net displacement, not speed or path length; a loop
ending near its start can therefore be tagged stationary. Evaluation reuses
these rules unchanged, except that insufficient input is `unclassified`.

The output labels are:

- `stationary`
- `straight`
- `turn_left_mild`
- `turn_left_sharp`
- `turn_right_mild`
- `turn_right_sharp`
- `u_turn`
- `merge_left`
- `merge_right`

## Default Parameters

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `stationary_min_displacement` | 2.0 m | Displacement below which the trajectory is stationary. |
| `straight_max_turn_deg` | 20° | Minimum absolute heading change classified as a turn. |
| `mild_max_turn_deg` | 60° | Upper boundary for a mild turn. |
| `uturn_min_turn_deg` | 150° | Minimum absolute heading change for a U-turn. |
| `merge_min_lateral_offset` | 2.0 m | Minimum lateral offset for a merge when the heading remains approximately straight. |
| `min_points` | 3 | Minimum trajectory length required for motion analysis. |
| `heading_epsilon_meters` | 0.1 m | Minimum separation used to estimate a heading. |

The defaults assume world coordinates measured in metres. The tagger does not
guess the coordinate system or disable itself for image datasets. Labels
calculated from pixel trajectories should not be interpreted as metric motion
classifications.

## Functions

| Function | Input | Output | Purpose |
| --- | --- | --- | --- |
| `TrajectoryTagger(**thresholds)` | Optional threshold overrides | Configured tagger | Creates the tagger and rejects unknown parameter names. |
| `tag_trajectory(trajectory)` | Ordered trajectory points | One `MotionPattern` string | Applies the complete classification algorithm. |
| `_as_xy_array(trajectory)` | Array-like points | Finite NumPy `[T, 2]` array | Validates the trajectory and keeps its XY coordinates. |
| `_initial_heading(points)` | Validated XY points | Heading in radians | Finds the first reliable movement direction. |
| `_final_heading(points)` | Validated XY points | Heading in radians | Finds the last reliable movement direction. |
| `_lateral_offset(points, initial_heading)` | Points and initial heading | Signed lateral distance | Measures final sideways displacement in the initial-heading frame. |
| `_wrap_degrees(angle_deg)` | Angle in degrees | Angle in `(-180°, 180°]` | Normalizes heading change before classification. |

Once a frame has been inspected, the GUI frame-result cache retains its tagged
visualization items. The same frame is therefore not tagged again while it
remains cached.
