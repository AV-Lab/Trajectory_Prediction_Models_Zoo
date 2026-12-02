# VisPy Frame Preparation

`gui/visualization/vispy_frame.py` contains `FrameDataBuilder`. It converts one
inspection result into the NumPy arrays consumed by the VisPy scene.

It does not create VisPy objects and does not handle GUI events.

## Input and Output

The input contains inspection items, visualization context, and statistics for
one frame. The output contains arrays for:

- current-agent markers;
- observed trajectories;
- ground-truth trajectories;
- predicted trajectories;
- covariance ellipses;
- agent and ego boxes;
- LiDAR points;
- map layers;
- image data;
- hover targets and camera-follow information.

## Coordinate Handling

World-coordinate data is translated around a local `world_origin` before it is
sent to VisPy. This keeps numeric values small and improves rendering stability.
The chosen origin depends on the active mode and available ego or agent data.

Trajectory mode uses small fixed Z offsets to keep overlapping planar layers
visible. LiDAR modes preserve meaningful height while placing trajectory
overlays slightly above the point cloud.

Image mode uses image coordinates and image-space boxes. World-coordinate 3D
boxes follow `[center_x, center_y, center_z, length, width, height]`.

## Map Geometry

The builder converts map-layer polylines into line-segment arrays. It retains
the most recently prepared map geometry when the map-region key is unchanged.
This is a geometry cache inside frame preparation; it is different from the
window's frame and draw-payload caches.

