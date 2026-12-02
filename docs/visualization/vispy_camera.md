# VisPy Camera

`gui/visualization/vispy_camera.py` contains `CameraController`. It provides one
place for all camera movement used by the inspection window.

## Supported Operations

- Reset the world or image view.
- Follow the current ego or scene center.
- Switch to top, front, left, or right views.
- Rotate and tilt the camera.
- Pan through buttons or mouse dragging.
- Orbit through mouse dragging.
- Zoom with the mouse wheel.
- Project world points for hover detection.

World and image views use different reset behavior. Image mode frames the
image in a planar camera, while trajectory, map, and LiDAR modes use the 3D
turntable camera.

The controller stores manual offsets separately from the follow center. This
allows the camera to follow a moving ego vehicle without discarding a user's
pan adjustment.
