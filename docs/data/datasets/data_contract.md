# Data integration contract

Standard dataset integration uses a native reader that returns the canonical
scene-window format consumed by the generic scene and track dataloaders.
OPV2V, DeepAccident and EMT are registered as `opv2v`, `deepaccident` and `emt`
and read raw dataset roots directly. Each dataset class owns native parsing
and canonical sample construction.

By default, readers preserve their existing physical coordinates. A shared
schema alone does not align their axes. Supported metric readers accept
`common_coordinates=True` (training CLI: `--dataset.common_coordinates true`)
to return Waymo-style coordinates before model preprocessing: metres,
right-handed XY with Z up, heading in radians counter-clockwise from +X,
wrapped to `[-pi, pi)`. Scene/city origins remain local to each dataset. Missing
headings remain `None`; two-dimensional sources do not acquire measured Z.

### Common coordinates and cross-dataset evaluation

| Reader/source | Opt-in operation |
| --- | --- |
| Waymo, Argoverse 1, Argoverse 2 | Preserve metric positions and wrap available headings. |
| inD, rounD, uniD, exiD, hetroD | Preserve metric positions and wrap the radians already produced by the LevelX reader. |
| highD | Reflect Y and heading, after the existing corner-to-centre conversion. |
| OPV2V | Reflect CARLA world Y and heading; reconcile the known 20 Hz frame counter with 10 Hz saved frames. |
| DeepAccident | Recover the legacy heading/velocity convention using each scene's calibration, then reflect world Y. |

V2V4Real is [excluded from supported datasets](sota_datasets.md#excluded-datasets)
because of unresolved temporal annotation jitter and cross-vehicle reference
disagreement. Its retained coordinate profile supports historical files and
diagnostics; it does not establish reliable trajectory ground truth.

The LevelX products do not all share raw axes: the
[highD format](https://levelxdata.com/wp-content/uploads/2023/10/highD-Format.pdf)
uses image-oriented, Y-down positions at the bounding-box corner, whereas the
[inD format](https://levelxdata.com/wp-content/uploads/2024/03/inD-Format_1_1.pdf)
uses metric centroids in a local UTM frame. TrajZoo already centres highD boxes
and converts LevelX headings from degrees to radians; common mode adds the
remaining axis correction. The
[vendor reader](https://github.com/ika-rwth-aachen/drone-dataset-tools/blob/master/src/tracks_import.py)
constructs LevelX box directions from `cos(heading), sin(heading)`, confirming
the positive-X, counter-clockwise convention.

nuScenes, ETH/UCY and pixel datasets are outside this option. nuScenes remains
at its native 2 Hz and cannot be used with a checkpoint requiring 10 Hz.
Common coordinates require a verified source profile; unknown conventions fail
when the option is enabled. DeepAccident requires each scene's `lidar_to_world`
calibration; missing or singular planar calibration cannot recover its legacy
kinematic features and raises an error in common mode.

An axis change applies coherently to trajectories, current and ego states,
velocity/acceleration vectors, box centres, existing map geometry, and scene
origins. Box dimensions, map topology, agent roles and IDs retain their meaning.
Map and box schemas do not change. Sensor files stay in their native local
frames: a world Y reflection changes `lidar_to_world` by `F @ T`, where
`F=diag(1,-1,1,1)`. Camera-to-LiDAR transforms and intrinsics stay local.
Native scene readers transform scenes before trajectory windows are built;
raw source files are never rewritten.

Coordinate conversion does not resample trajectories. Configure matching
`sample_fps`, `obs_len`, and `pred_len` for training and evaluation. Waymo and
Argoverse readers are fixed at 10 Hz; LevelX readers can resample to 10 Hz.
Common-coordinate conversion does not validate timestamp spacing against FPS;
temporal compatibility is separate from coordinate orientation.

Training saves the resolved units, convention, transform version, FPS and
sequence lengths in `config.data.input_contract`. Evaluation inherits the
checkpoint's common-coordinate setting and FPS unless explicitly supplied,
then checks actual target inputs before computing metrics. Legacy checkpoints
can still evaluate their original source; cross-dataset use requires enough
saved information to establish compatibility. Evaluation results include the
resolved contract and underlying source dataset.

```bash
# Native LevelX defaults remain unchanged; opt in and select the desired rate.
python train.py --dataset levelx --data_path /path/to/inD \
  --dataset.common_coordinates true --dataset.sample_fps 10

# Inherits the trained coordinate setting and requires the same FPS/horizons.
python evaluate.py --checkpoint_path /path/to/checkpoint.pth \
  --dataset argoverse2 --data_path /path/to/argoverse2 --split val
```

Trajectory-cache namespaces distinguish common and default outputs. Clustering
and calibration artifacts record the common convention and transform version
and reject a mixture with default-coordinate artifacts.

## Native dataset classes

Custom datasets are implemented under `core/data/datasets/`, for example
`core/data/datasets/single_vehicle/argoverse1_dataset.py`, and registered through a YAML spec
under `core/training/registry/specs/datasets/`. A registered dataset class is
the standard interface for new integrations, regardless of dataset size.
Reader modules use `single_vehicle/` or `multi_vehicle/` subpackages; the
shared base, prepared-view reader and category mappings remain in the dataset
package root.

Every standard dataset returns one generic scene-window sample. A scenario is
a sequence of scenes, where each scene is a snapshot at time `t`. For every
valid time `t`, the dataset returns the following format.

### Format

```python
{
    "sample_id": str,       # Unique identifier for this scene-window sample.
    "scenario_id": str,     # Identifier of the parent temporal sequence.
    "scene_id": str | int,  # Identifier of the current scene at time t.

    "objects": [  # Agent trajectory windows associated with the current scene.
        {
            "track_id": str,    # Agent identifier, stable within the scenario.
            "agent_class": str, # Canonical agent category, such as vehicle.

            # Whether the model must predict this agent. Training/evaluation
            # also supervise it when future ground truth is available.
            "target_agent": bool,
            # Whether this object may be selected as a trajectory-model input,
            # rather than being retained only as surrounding scene context.
            "use_as_past": bool,
            # Whether this agent may provide context to another target agent.
            "use_as_context": bool,

            # Chronological positions strictly before time t: [[x, y], ...].
            "past_traj": list[list[float]],
            "current_state": {
                "center": list[float],          # Position [x, y] at time t.
                "heading": float | None,        # Heading in radians at time t.
                "velocity": list[float] | None, # Velocity [vx, vy] at time t.
                # Optional [center_x, center_y, center_z, length, width, height].
                "bbox": list[float] | None,
            },
            # Chronological ground-truth positions after time t.
            "future_traj": list[list[float]],

            # Headings aligned one-to-one with past_traj.
            "past_heading": list[float | None],
            # Velocities aligned one-to-one with past_traj.
            "past_velocity": list[list[float] | None],
            # Headings aligned one-to-one with future_traj.
            "future_heading": list[float | None],
            # Velocities aligned one-to-one with future_traj.
            "future_velocity": list[list[float] | None],

            "metadata": {
                "raw_class": str, # Required native category name.
                # Optional image-space [center_x, center_y, width, height].
                "image_bbox": list[float] | None,
                # Additional dataset-specific fields may follow.
            },
        },
    ],

    # Ego vehicle state at time t, or None when the dataset has no ego vehicle.
    "ego_state": {
        "state": {
            "center": list[float],          # Required position [x, y].
            "heading": float | None,        # Optional heading in radians.
            "velocity": list[float] | None, # Optional velocity [vx, vy].
            # Optional [center_x, center_y, center_z, length, width, height].
            "bbox": list[float] | None,
        },
    } | None,
    "map_data": dict | None, # Optional map data for this sample.

    # Sensor file references and calibration, or None when unavailable.
    "sensors_data": {
        # Camera image paths. List order defines the camera order used below.
        "images": list[str],
        # LiDAR file path, or None when LiDAR is unavailable.
        "lidar": str | None,
        "calibration": {
            # Homogeneous 4x4 transform from the LiDAR frame to world frame.
            "lidar_to_world": list[list[float]] | None,
            # One homogeneous 4x4 camera-to-LiDAR transform per image.
            "camera_to_lidar": list[list[list[float]] | None],
            # One 3x3 camera-intrinsic matrix per image.
            "camera_intrinsics": list[list[list[float]] | None],
        } | None,
    } | None,

    "metadata": dict, # Dataset-specific sample metadata.
}
```

<p style="color: #2eaf5d;"><strong>3D BOUNDING-BOX CONVENTION: Every world-coordinate 3D box uses <code>[center_x, center_y, center_z, length, width, height]</code>. The Z value is the geometric center of the box, never its ground or bottom coordinate. Length, width, and height are full dimensions, never half-extents. A reader whose source uses a ground-level Z or half-extents must convert those values before producing a TrajZoo sample.</strong></p>

The object's yaw is stored in `current_state.heading`. An image-space 2D box is
stored separately as `metadata.image_bbox` using
`[center_x, center_y, width, height]`; it must never be placed in
`current_state.bbox`.

Datasets store image and LiDAR file paths in `sensors_data`. When a dataloader
uses `load_sensors=true`, it materializes those files without changing the
structure: `images` becomes an ordered list of image arrays, `lidar` becomes an
XYZ point array, and `calibration` remains unchanged.

```python
{
    "images": list[np.ndarray],
    "lidar": np.ndarray | None, # Shape [N, 3].
    "calibration": dict | None,
}
```

### Temporal rules

- The trajectory is split into `past_traj` before time `t`, `current_state` at
  time `t`, and `future_traj` after time `t`.
- The model preprocessor automatically appends the current position to the
  observed trajectory. Therefore, for `obs_len=10`, a full observation contains
  nine points in `past_traj` and one point in `current_state`.
- Dataset samples must not contain padding. Model preprocessors create
  fixed-size tensors, padding, and validity masks.
- `native_fps` is the frequency of trajectory states in the native source.
  `sample_fps` is the frequency returned by the dataset after optional
  resampling. Both resolved numeric values belong in sample metadata.
- Users may express `obs_len` and `pred_len` as point counts (`8`, `12`) or
  duration strings (`3.2s`, `4.8s`). Durations are multiplied by `sample_fps`
  and must produce an integer number of points. Internally, both values are
  always stored and passed to models as integer point counts.
- `sliding_window` is applied after temporal resampling. It changes the spacing
  between sample anchors but never the spacing between points inside a sample.

#### Agent roles and temporal eligibility

Role assignment and temporal eligibility are separate decisions.

First, the dataset determines an object's role:

| Native dataset information | TrajZoo role assignment |
| --- | --- |
| The dataset defines prediction targets and context agents | Preserve those native roles exactly. |
| The dataset does not define agent roles | Every retained object uses `target_agent=true`, `use_as_past=true`, and `use_as_context=true`. |

Second, the dataset checks whether that object has enough consecutive states.
The full `obs_len` includes `current_state`. Past states form a consecutive
suffix ending at the current state. Future states form a consecutive prefix
beginning immediately after it. A temporal gap ends the usable sequence.

For annotated splits, training and its validation loader require the full
`pred_len` future. Evaluation accepts an available future of one to `pred_len`
consecutive points by constructing the dataset with `allow_partial_future=True`.
The reader applies the future requirement to the window and to individual
objects according to its native role policy.

For a native annotation-free test split, the reader requires the full
`obs_len` and preserves the dataset's native roles. If that dataset has no
native roles, every retained object uses all three flags above.

### Map data

`map_data` may be `None` when a dataset has no map. When it is a dictionary,
it must use the common vector-map contract below. Dataset readers
are responsible for translating native map formats into this
structure; model-specific map preprocessors consume it afterward.

```python
{
    # True exactly when at least one geometry list below is non-empty.
    "available": bool,
    # Name of the coordinate frame shared by all geometry in this map.
    "coordinate_frame": str,

    "lanes": [
        {
            "id": str,                         # Unique lane identifier.
            "centerline": [[x, y], ...],       # At least two points.
            "predecessors": [str, ...],        # Incoming lane identifiers.
            "successors": [str, ...],          # Outgoing lane identifiers.
            "left_neighbor": str | None,       # Adjacent left lane.
            "right_neighbor": str | None,      # Adjacent right lane.
            "is_intersection": bool | None,
            "has_traffic_control": bool | None,
            "turn_direction": "left" | "right" | "none" | None,
        },
        ...
    ],
    "polygons": [
        {
            "id": str,
            "type": "crosswalk" | "drivable_area" | "intersection",
            "polygon": [[x, y], ...],          # At least three points.
        },
        ...
    ],
    "polylines": [
        {
            "id": str,
            "type": "road_edge" | "road_line",
            "polyline": [[x, y], ...],         # At least two points.
        },
        ...
    ],
    # Dataset-specific provenance, paths, map identifiers, or location data.
    "source": dict,
}
```

All coordinates inside one `map_data` dictionary must use its declared
`coordinate_frame`. The common contract stores geometry and topology only; it
does not prescribe centering, rotation, vectorization, rasterization, padding,
or truncation. Those operations belong to model preprocessors.

### Categories and category mapping

Every object uses one of the following canonical values in `agent_class`:

```text
vehicle
pedestrian
cyclist
motorcyclist
other_vru
unknown
```

The original dataset category must also be preserved in
`metadata.raw_class`. See [Category mapping](../categories/categories_mapping.md)
for the XML format, native mapping and validation rules.

### Sensors

Sensor data is optional and remains path-based until a dataloader is configured
with `load_sensors=true`. See [Sensors](../sensors.md) for the package structure,
supported files, calibration format, and materialized output.


### BaseDataset

TrajZoo provides `BaseDataset` as the base class for native and custom datasets.
It handles recording selection, common sampling parameters and temporal-index
helpers. Each dataset implements its own source loading and canonical sample
construction.

#### Parameters

| Parameter | Recommended YAML default | Description |
| --- | ---: | --- |
| `obs_len` | Dataset-specific | Maximum observation length as a point count or duration string such as `3.2s`; includes `current_state`. |
| `pred_len` | Dataset-specific | Maximum future trajectory length as a point count or duration string such as `4.8s`. |
| `native_fps` | Dataset-specific | Frequency of native trajectory states. `null` allows a recording to provide its own rate. |
| `sample_fps` | Dataset-specific | Frequency returned by the dataset. `null` preserves the resolved native rate. |
| `sliding_window` | `1` | Stride between consecutive valid scene anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of indexed data to retain. |
| `sample_seed` | `42` | Seed used for deterministic subsampling. |

Some datasets locked to their benchmark timing expose only `native_fps` and
pass that fixed rate to the shared sampling contract internally. OPV2V,
DeepAccident and EMT expose both parameters for configuration compatibility,
but currently accept only `null` or `10.0` and perform no resampling. Readers
that support temporal resampling accept their documented output rates.

#### Resampling support

| Dataset reader | Resampling | Frequency behavior |
| --- | --- | --- |
| Argoverse 1 | No | Locked to the native 10 Hz benchmark rate. |
| Argoverse 2 | No | Locked to the native 10 Hz benchmark rate. |
| ETH/UCY | No | Locked to the prepared 2.5 Hz benchmark rate. |
| nuScenes | No | Locked to the native 2 Hz keyframe rate. |
| Waymo Motion | No | Locked to the native 10 Hz benchmark rate. |
| SDD | Yes | Native 30 Hz trajectories are resampled to `sample_fps`. |
| LevelX (inD, rounD, uniD, exiD) | Yes | Recording-native trajectories are resampled to `sample_fps`. |
| highD | Yes | Native 25 Hz trajectories are resampled to `sample_fps`. |
| hetroD | Yes | Recording-native 25/30 Hz trajectories are resampled to `sample_fps`. |
| OPV2V, DeepAccident, EMT | No | Fixed at 10 Hz; `sample_fps` must be `null` or `10.0`. |

For locked datasets, changing `obs_len` or `pred_len` changes the number of
native-rate points, not their temporal spacing.

#### Sequence-length syntax

`obs_len` and `pred_len` accept either a point count or a duration:

| User value | Meaning at `sample_fps=2.5` | Resolved internal value |
| --- | --- | ---: |
| `8` or `"8"` | Eight trajectory points | `8` |
| `"3.2s"` | `3.2 × 2.5` trajectory points | `8` |
| `"4.8s"` | `4.8 × 2.5` trajectory points | `12` |

The conversion follows `points = seconds × sample_fps`. The result must be a
positive integer; for example, `"3s"` is invalid at 2.5 Hz because it produces
7.5 points. If `sample_fps` is `null`, a fixed `native_fps` is used. A dataset
whose native rate is resolved separately for each recording must configure a
fixed `sample_fps` before duration syntax can be used.

The shared resolver in `core/utils/sequence_lengths.py` converts both lengths
to integer point counts used throughout datasets, dataloaders, models,
checkpoints, and evaluation.

#### Functions

| Function | Description |
| --- | --- |
| `_validate_parameters()` | Validates the shared parameter values. |
| `select_sources(...)` | Keeps the requested recording IDs before window construction and exposes the available IDs for splitting. |
| `select_fraction(items)` | Returns a deterministic fraction of scenarios or recording references. |
| `_resolve_fps(native_fps=None)` | Resolves fixed or recording-specific native and output frequencies. |
| `_resampled_timestamps(timestamps, native_fps=None)` | Builds the exact uniform timeline requested by `sample_fps`. |
| `_resample_positions(...)` | Linearly interpolates required position vectors. |
| `resample_vector_features(...)` | Interpolates optional vector features such as velocity or acceleration without bridging missing values. |
| `_resample_headings(...)` | Interpolates headings along the shortest angular path. |
| `_sampling_metadata(native_fps=None)` | Returns the resolved numeric frequencies for sample metadata. |
| `current_scene_indices(num_scenes)` | Returns valid current-scene sample anchors. |
| `past_scene_indices(current_index)` | Returns up to `obs_len - 1` past-scene indices for one anchor. |
| `future_scene_indices(num_scenes, current_index)` | Returns up to `pred_len` future-scene indices for one anchor. |
| `consecutive_agent_past_indices(candidate_indices, is_available)` | Keeps an individual agent's consecutive past suffix and returns `None` when the observations including the current state fall short of `obs_len`. |
| `consecutive_agent_future_indices(candidate_indices, is_available)` | Keeps an individual agent's consecutive future prefix for the reader's eligibility check. |
| `__len__()` | Returns the number of entries stored in `samples`. |
| `__getitem__(index)` | Defines the dataset interface; the custom dataset must implement it. |

A custom dataset must populate the indexable `samples` collection and
implement `__getitem__()` to return the canonical sample defined below. How
`samples` is stored depends on the dataset size.

#### Sample storage strategies

| Strategy | Recommended use | What `samples` stores | What `__getitem__()` does | TrajZoo examples |
| --- | --- | --- | --- | --- |
| Lazy indexing | Large native datasets | Lightweight references such as a file path, scenario ID, and current-scene index. | Loads the referenced data and constructs the canonical sample on demand. | Argoverse 1/2, Waymo, nuScenes, SDD, LevelX, highD, hetroD |
| Indexed scene windows | Native scene recordings | Lightweight source, observer-scenario and current-scene references, indexed by parsing selected annotations at startup. | Builds a sample from a bounded recording cache; reparses evicted recordings. | OPV2V, DeepAccident, EMT |
| Eager materialization | Small datasets | Fully constructed canonical samples. | Returns `samples[index]` directly. | ETH/UCY |

Lightweight references prevent overlapping windows from duplicating trajectory
data in memory and let dataloader workers construct requested samples in
parallel. Initialization work depends on the reader: some index paths or
record headers, while others parse annotations to determine eligible windows.
For example, an Argoverse lazy reference contains only enough information to
locate and construct one sample:

```python
{
    "path": Path(".../12345.csv"),
    "scenario_id": "12345",
    "current_index": 19,
}
```

For a small dataset, initialization may construct the canonical samples once:

```python
self.samples = self._build_samples()

def __getitem__(self, index):
    return self.samples[index]
```

### Self-contained native readers

`OPV2VDataset`, `DeepAccidentDataset` and `EMTDataset` each inherit directly
from `BaseDataset`. Each dataset module contains its parsing,
source discovery, window indexing, recording cache and canonical sample
construction.

Each native dataset supplies its discovered recording IDs to `BaseDataset`.
`BaseDataset` reads the training manifest during dataset construction and filters
the recordings before the native dataset builds windows. Cooperative observer
views share a physical recording ID. Splitting discovers the available IDs
without building windows and loads the held-out recordings for export.

Initialization then parses selected annotations and constructs temporary
windows to index eligible references, stopping at `max_scenarios` when
configured. It retains references rather than every overlapping output sample.
This startup includes annotation parsing. Later requests reuse parsed scenes
in an LRU cache bounded by `recording_cache_size` (default `1` physical
recording); an evicted recording is parsed again when requested.

OPV2V and DeepAccident preserve ordered, training-only cross-observer
deduplication, with covered object IDs reset each frame. Their default world
positions, kinematic features, IDs and sensor paths retain their existing
conventions; `common_coordinates=true` applies the existing repairs in memory. EMT keeps
image-plane pixel centers and image boxes, has no metric common-coordinate
option, and supplies no ego state or measured heading/velocity. All three
currently run at 10 Hz without resampling. Parsing belongs to each native
dataset module. See the [native reader guide](sota_datasets.md#opv2v-deepaccident-and-emt)
for raw layouts, registry parameters and examples.
