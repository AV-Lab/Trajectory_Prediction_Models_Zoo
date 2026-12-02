# Supported native datasets

All readers follow the shared [agent-role and temporal-eligibility
policy](data_contract.md#agent-roles-and-temporal-eligibility). Dataset-native
roles are preserved. Readers without native roles mark every temporally
eligible object as a target, past input, and context agent. On annotated
splits, every emitted object must have the full observation history and
satisfy the selected future requirement. Native annotation-free splits
require only the observation history.

| Dataset | Native agent roles | Annotated splits | Annotation-free split | Role used when none is provided |
| --- | --- | --- | --- | --- |
| Argoverse 1 | `AGENT` target; `OTHERS` context | `train`, `val` | `test`, `test_obs` | Not applicable |
| Argoverse 2 | Focal/scored targets; fragment/unscored context | `train`, `val` | `test` | Not applicable |
| ETH/UCY | None | `train`, `val`, `test` | None | All retained pedestrians are targets, past inputs, and context agents. |
| SDD | None | `train`, `val`, `test` | None | All retained tracks are targets, past inputs, and context agents. |
| nuScenes | None | `train`, `val`, `mini_train`, `mini_val` | `test` | All retained dynamic agents are targets, past inputs, and context agents. |
| Waymo Motion | `tracks_to_predict` on `train_9s`, `val`, and `test`; none on `train_20s` | `train_9s`, `train_20s`, `val` | `test` | All retained non-SDC `train_20s` agents are targets, past inputs, and context agents. |
| LevelX, highD, hetroD | None | `train`, `val`, `test` | None | All retained tracks are targets, past inputs, and context agents. |
| OPV2V | None | `train`, `valid`, `test` | None | All retained objects are targets, past inputs, and context agents; training deduplicates observations across CAVs per frame. |
| DeepAccident | None | `train`, `valid` | Not supported by this annotated reader | All retained objects are targets, past inputs, and context agents; training deduplicates observations across observers per frame. |
| EMT | None | `train`, `test` | None | All retained tracks are targets, past inputs, and context agents. |

## OPV2V, DeepAccident and EMT

These datasets use registered native readers and accept raw dataset roots
directly. Each class inherits directly from `BaseDataset` and owns
its raw parsing, source indexing, recording cache and sample construction.

| Registry name | Class | Raw inputs under `root` | Coordinates |
| --- | --- | --- | --- |
| `opv2v` | `core.data.datasets.multi_vehicle.opv2v_dataset.OPV2VDataset` | `<split>/<scenario>/<cav>/*.yaml`, with the corresponding sensor files. | CARLA world coordinates in meters by default. |
| `deepaccident` | `core.data.datasets.multi_vehicle.deepaccident_dataset.DeepAccidentDataset` | `<split>/.../<agent>/label/<recording>/*.txt` and matching `<agent>/calib/<recording>/*.pkl`. | Legacy world positions and kinematic features in meters by default. |
| `emt` | `core.data.datasets.single_vehicle.emt_dataset.EMTDataset` | `metadata.txt`, `annotations/prediction/<video>.json` and `frames/<video>/`. | Image coordinates in pixels. |

OPV2V accepts `train`, `valid` and `test`. DeepAccident's forecasting annotations
are available in `train` and `valid`; its annotation-free test release does not
produce trajectory windows through this reader. EMT uses the annotated
`train` and `test` video lists in `metadata.txt`; pass the release's `data`
directory as `root` when that is where the metadata file is stored.

### Direct loading

Run from the repository root, with `--data_path` pointing to raw data:

```bash
python explore.py --dataset opv2v --data_path /path/to/OPV2V --split valid --obs_len 10 --pred_len 20

python explore.py --dataset deepaccident --data_path /path/to/DeepAccident --split valid --obs_len 10 --pred_len 20

python explore.py --dataset emt --data_path /path/to/emt-dataset/data --split test --obs_len 10 --pred_len 20
```

Training and evaluation use the same dataset names and raw roots. Native
readers own their parsing and do not rewrite raw data.

### Recording selection, indexing and memory

One physical recording is one source group: all CAV views of an OPV2V scenario,
all observer views of a DeepAccident recording, or one EMT video. `BaseDataset`
applies the recording ID selection before the native dataset builds windows.
Splitting can discover those IDs without building windows.

`sample_fraction` then selects physical recordings deterministically. During
initialization, the reader parses selected annotations and constructs temporary
windows to determine which anchors satisfy the observation and future
requirements. It retains lightweight window references rather than every overlapping
trajectory window. Startup therefore includes annotation parsing. The optional
`max_scenarios` cap stops indexing after the requested number of nonempty
observer scenarios, or videos for EMT.

`__getitem__()` builds the requested sample from parsed scenes. A bounded LRU
cache retains up to `recording_cache_size` physical recordings, defaulting to
one; a cooperative recording includes all its observer views. Access to an
evicted recording reparses its annotations. Images and LiDAR remain sensor
paths until a dataloader requests their payloads. No vector map is supplied by
these readers.

### Timing, coordinates and cooperative observations

All three readers currently accept only the native 10 Hz rate. `native_fps`
must be `null` or `10.0`, and `sample_fps` must be `null` or `10.0`; other rates
are rejected. They do not resample. Numeric frame spacing and historical scene
timestamps are preserved by default.

OPV2V converts speeds from kilometres per hour to metres per second, box
half-extents to full dimensions, and local box-center offsets to geometric
world centers. DeepAccident retains the transformed label Z and full box
dimensions. EMT derives pixel centers from image boxes and preserves those
boxes in `metadata.image_bbox`, without inferring metric geometry or velocity.

OPV2V and DeepAccident support `--dataset.common_coordinates true`. OPV2V
reflects CARLA world Y and repairs its recognized historical counter/timestamp
pattern. DeepAccident applies its existing calibration-based heading/velocity
repairs and world Y reflection. These operations happen in memory before
windowing and preserve the existing common-coordinate behavior. EMT remains
pixel-based and exposes no `common_coordinates` registry parameter.

OPV2V's numeric frame IDs count simulator ticks at 20 Hz, while the
[OpenCDA recorder](https://github.com/ucla-mobility/OpenCDA/blob/main/opencda/core/common/data_dumper.py)
saves every second tick at 10 Hz. The default timeline retains the historical
`(frame_id - first_frame_id) / 10` timestamps. When common mode recognizes this
signature, it uses `/ 20` instead: normal adjacent saved frames become 0.1
seconds apart, while gaps and irregular frame spacing remain represented.

DeepAccident positions use `ego_to_world @ lidar_to_ego`, with the labelled ego
pose as a fallback. Default reading retains the legacy label-yaw and Y-velocity
sign changes before world projection, and the supplied world ego velocity.
Common mode uses the full planar calibration inverse and the label yaw to
recover object features before reflecting world Y. Repair requires each
scene's finite `lidar_to_world` matrix, an invertible XY projection and a heading
for every velocity-bearing object; missing required features raise an error.

The DeepAccident convention was checked against actual training and validation
recordings, including tilted sensors. FrontLeft camera mounts have negative
LiDAR Y and FrontRight mounts positive LiDAR Y, confirming the required
reflection under [CARLA's X-forward, Y-right, Z-up axes](https://carla.readthedocs.io/en/latest/coordinates/).
The [release's data converter](https://github.com/tianqi-wang1996/DeepAccident/blob/main/tools/data_converter/carla_converter.py)
also documents the selective yaw and velocity sign changes. Common-mode
repairs preserve box dimensions and local camera calibration.

Training keeps the existing ordered, per-frame cooperative deduplication:
OPV2V processes CAV directories in lexicographic order; DeepAccident processes `ego_vehicle`,
`ego_vehicle_behind`, `other_vehicle`, then `other_vehicle_behind`. Later
observers retain only object IDs not covered by an earlier observer in that
same frame. The covered set resets each frame. Validation and annotated test
data retain every observer's objects. Each observer keeps its own scenario ID,
ego state and sensor paths. Native categories remain in `metadata.raw_class`.

### Parameters

Defaults come from [opv2v.yaml](../../../core/training/registry/specs/datasets/opv2v.yaml),
[deepaccident.yaml](../../../core/training/registry/specs/datasets/deepaccident.yaml)
and [emt.yaml](../../../core/training/registry/specs/datasets/emt.yaml).

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Raw root described above; CLI entry points supply it through `--data_path`. |
| `split` | Required | OPV2V/DeepAccident: `train`, `valid`, `test`; DeepAccident test has no trajectory annotations. EMT: `train`, `test`. |
| `obs_len` | `10` | Maximum observation point count, including the current state. |
| `pred_len` | `20` | Maximum future point count. |
| `native_fps` | `10.0` | Fixed native rate; `null` resolves to 10 Hz. |
| `sample_fps` | `null` | Preserves 10 Hz; only `null` or `10.0` is accepted. |
| `sliding_window` | `1` | Stride between eligible scene anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of reserved physical recordings retained. |
| `sample_seed` | `42` | Seed for fractional source selection. |
| `max_scenarios` | `null` | Cap on observer scenarios or videos that produce eligible windows. |
| `load_map` | `false` | Keep disabled; these readers supply no vector map. |
| `recording_cache_size` | `1` | Maximum parsed physical recordings retained. |
| `common_coordinates` | `false` | OPV2V and DeepAccident only: opt in to the existing metric common convention. |
| `camera_sensors` | `[camera0, camera1, camera2, camera3]` | OPV2V only: camera sensor/path order. |
| `agents` | `[ego_vehicle, ego_vehicle_behind, other_vehicle, other_vehicle_behind]` | DeepAccident only: observers included during discovery; canonical order is retained. |

## Argoverse 1

`Argoverse1Dataset` reads the native Argoverse 1 Motion Forecasting CSV files
without creating a converted copy. It inherits from `BaseDataset`
and uses lazy indexing, so CSV content is loaded only when a sample is
requested.

Argoverse 1 assigns agent roles as follows:

```python
# AGENT
target_agent = True
use_as_past = True
use_as_context = True

# OTHERS
target_agent = False
use_as_past = False
use_as_context = True
```

On `train` and `val`, both `AGENT` and `OTHERS` must have the full observation
history and satisfy the selected future requirement. The observation-only
`test` and `test_obs` splits require only the full observation history.

| Item | Description |
| --- | --- |
| Class | `core.data.datasets.single_vehicle.argoverse1_dataset.Argoverse1Dataset` |
| Registry name | `argoverse1` |
| Aliases | `argoverse_1`, `av1` |
| Storage | Native CSV files, one scenario per file |
| Sampling rate | 10 Hz |
| Scenario length | 50 scenes for train/validation; 20 observed scenes for test |
| Official forecasting window | 20 observed scenes and 30 future scenes |
| Maps | Native Argoverse city-map XML converted to the unified vector-map contract |
| Sensors | Not provided by the motion-forecasting dataset |

### Category mapping

Argoverse 1 uses `OBJECT_TYPE` to describe an object's forecasting role rather
than a complete semantic taxonomy. The mapping is defined in
`core/data/datasets/mappings/argoverse1.xml`:

| Native `OBJECT_TYPE` | Canonical category | Reason |
| --- | --- | --- |
| `AGENT` | `vehicle` | The forecasting target is an interesting vehicle trajectory. |
| `AV` | `vehicle` | The autonomous vehicle is represented through `ego_state`. |
| `OTHERS` | `unknown` | The label may represent different actor types and provides no semantic class. |

### Expected directory layout

```text
root/
├── forecasting_train_v1.1/train/data/*.csv
├── forecasting_val_v1.1/val/data/*.csv
├── forecasting_test_v1.1/test_obs/data/*.csv
└── hd_maps/map_files/
```

### Parameters

Defaults come from
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/argoverse1.yaml" style="color: #2eaf5d;"><code>argoverse1.yaml</code></a>.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Root directory containing the forecasting splits and HD maps. |
| `category_mapping` | `argoverse1` | XML category mapping under `core/data/datasets/mappings/`. |
| `split` | Required | One of `train`, `val`, `test`, or `test_obs`. |
| `obs_len` | `20` | Maximum observation length, including the current scene. |
| `pred_len` | `30` | Maximum future trajectory length. |
| `native_fps` | `10.0` | Fixed benchmark frequency; do not change. This dataset does not expose `sample_fps`. |
| `sliding_window` | `1` | Stride between consecutive valid current-scene anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of scenario CSV files retained. |
| `sample_seed` | `42` | Seed used for fractional scenario selection. |
| `max_scenarios` | `null` | Optional cap applied after `sample_fraction`. |
| `load_map` | `false` | Parse and attach local lane geometry when enabled. |
| `map_radius` | `150.0` | Maximum lane distance from the sample center, in metres. Used only when `load_map=true`. |
| `max_map_polylines` | `900` | Maximum number of retained lanes. Used only when `load_map=true`. |

### Functions

| Function | Description |
| --- | --- |
| `__init__()` | Resolves the split, map configuration, fixed window anchors, and lazy sample index. |
| `_validate_parameters()` | Validates the split, scenario cap, and map-processing values. |
| `_build_index()` | Stores one lightweight reference per scenario and current-scene anchor. |
| `_load_rows()` | Reads one native scenario CSV. |
| `_build_tracks()` | Groups CSV rows into ordered per-agent position timelines. |
| `_build_sample()` | Builds one canonical TrajZoo scene-window sample from a lazy reference. |
| `_build_object()` | Converts one `AGENT` or `OTHERS` track into the unified object format. |
| `_ego_state()` | Converts the native `AV` track at the current scene into `ego_state`. |
| `_build_map_data()` | Creates the unified `map_data` envelope and optionally attaches geometry. |
| `_has_vector_content()` | Checks whether converted map geometry is non-empty. |
| `_map_center()` | Uses the AV position as map center, falling back to the mean object position. |
| `_build_local_vector_map()` | Retains nearby lanes using `map_radius` and `max_map_polylines`. |
| `_load_vector_map()` | Loads and caches the parsed city map. |
| `_parse_vector_map()` | Converts native XML lane geometry, topology, and attributes. |
| `__getitem__()` | Loads and constructs the sample referenced by `samples[index]`. |

The class also inherits the shared sampling and scene-index functions described
in the [data integration contract](data_contract.md).

### Map mapping

Argoverse 1 provides one HD map for Miami and one for Pittsburgh. When the user
enables map loading, the dataset converts the relevant native city-map XML into
the [common vector-map contract](data_contract.md#map-data). This step does not
rasterize the map or create model input tensors.

The conversion follows this sequence:

```text
current AV position
→ fall back to mean current agent position when AV is unavailable
→ load and cache the native city-map XML
→ keep lanes with a point inside map_radius
→ stop after max_map_polylines lanes
→ return unified lane geometry and topology
```

| Argoverse XML data | TrajZoo map field |
| --- | --- |
| Way identifier | Lane `id` |
| Referenced XML nodes | Lane `centerline` in the city coordinate frame |
| `predecessor` and `successor` tags | Lane topology lists |
| `l_neighbor_id` and `r_neighbor_id` tags | Left and right lane identifiers |
| `is_intersection` | Lane intersection flag |
| `has_traffic_control` | Lane traffic-control flag |
| `turn_direction` | Normalized lane turn direction |

Argoverse 1 contributes lane centerlines and topology. It does not populate
the common polygon or road-line lists. The `source` metadata records the city,
native map identifier, map directory, and XML path when they are available.

When the user sets `load_map=false`, map geometry is not parsed and `available`
remains false. When the user sets `load_map=true`, parsed lanes are attached
and `available` becomes true if at least one lane is retained. Model-specific
map preprocessors then consume this unified representation and perform their
own centering, rotation, vectorization, or rasterization.

### Sensors

The Argoverse 1 Motion Forecasting files contain trajectory centroids but no
camera or LiDAR payloads or references. Therefore every AV1 forecasting sample
returns `sensors_data=None`. Raw camera and LiDAR data belong to the separate
Argoverse 1 Tracking release and are not inferred or joined by this dataset.

## Argoverse 2

`Argoverse2Dataset` reads native Argoverse 2 Motion Forecasting parquet files
and scenario map JSON files without creating a converted copy. It inherits
from `BaseDataset` and uses lazy indexing: initialization stores
scenario paths and window anchors, while parquet and map content are loaded
only when required.

Argoverse 2 assigns agent roles as follows:

```python
# FOCAL_TRACK or SCORED_TRACK
target_agent = True
use_as_past = True
use_as_context = True

# TRACK_FRAGMENT or UNSCORED_TRACK
target_agent = False
use_as_past = False
use_as_context = True

# AV
# Represented by ego_state instead of objects.

# Static, background, and construction objects
# Excluded from objects.
```

On annotated splits, every track must have the full observation history and
satisfy the selected future requirement. Observation-only test tracks require
only the full observation history.

| Item | Description |
| --- | --- |
| Class | `core.data.datasets.single_vehicle.argoverse2_dataset.Argoverse2Dataset` |
| Registry name | `argoverse2` |
| Aliases | `argoverse_2`, `av2` |
| Storage | Native parquet and map JSON files, one directory per scenario |
| Sampling rate | 10 Hz |
| Scenario length | 110 scenes for train/validation; 50 observed scenes for test |
| Official forecasting window | 50 observed scenes and 60 future scenes |
| Maps | Per-scenario vector maps converted to the unified vector-map contract |
| Sensors | Not provided by the motion-forecasting dataset |

### Category mapping

The parquet `object_type` is converted through
`core/data/datasets/mappings/argoverse2.xml`:

| Native object type | Canonical category |
| --- | --- |
| `vehicle`, `bus`, `av` | `vehicle` |
| `pedestrian` | `pedestrian` |
| `cyclist`, `riderless_bicycle` | `cyclist` |
| `motorcyclist` | `motorcyclist` |
| `static`, `background`, `construction`, `unknown` | `unknown` |

Static, background, and construction objects are removed before canonical
objects are built. The `object_category` field is separate from semantic type:
it identifies `TRACK_FRAGMENT`, `UNSCORED_TRACK`, `SCORED_TRACK`, or
`FOCAL_TRACK` and determines the forecasting role.

### Expected directory layout

```text
root/
├── train/<scenario_id>/
│   ├── scenario_<scenario_id>.parquet
│   └── log_map_archive_<scenario_id>.json
├── val/<scenario_id>/
│   ├── scenario_<scenario_id>.parquet
│   └── log_map_archive_<scenario_id>.json
└── test/<scenario_id>/
    ├── scenario_<scenario_id>.parquet
    └── log_map_archive_<scenario_id>.json
```

### Parameters

Defaults come from
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/argoverse2.yaml" style="color: #2eaf5d;"><code>argoverse2.yaml</code></a>.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Root directory containing the native split directories. |
| `category_mapping` | `argoverse2` | XML category mapping under `core/data/datasets/mappings/`. |
| `split` | Required | One of `train`, `val`, `valid`, `validation`, or `test`. |
| `obs_len` | `10` | Maximum observation length, including the current scene. |
| `pred_len` | `20` | Maximum future trajectory length. |
| `native_fps` | `10.0` | Fixed benchmark frequency; do not change. This dataset does not expose `sample_fps`. |
| `sliding_window` | `1` | Stride between consecutive valid current-scene anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of scenario directories retained. |
| `sample_seed` | `42` | Seed used for fractional scenario selection. |
| `max_scenarios` | `null` | Optional cap applied after `sample_fraction`. |
| `load_map` | `false` | Parse and attach the scenario vector map when enabled. |
| `map_radius` | `150.0` | Maximum geometry distance from the sample center, in metres. |
| `max_map_polylines` | `1200` | Maximum number of retained lane centerlines. |
| `centerline_points` | `10` | Number of equally spaced midpoint samples used to derive a lane centerline from its boundaries. |

### Functions

| Group | Function | Description |
| --- | --- | --- |
| Parsing | `__init__()` | Resolves configuration, fixed scenario windows, and the lazy sample index. |
| Parsing | `_validate_parameters()` | Validates split, sampling, and map parameters. |
| Parsing | `_ensure_parquet_reader_available()` | Confirms that the parquet dependency is installed. |
| Parsing | `_scenario_paths()` | Resolves one scenario's parquet and map JSON paths. |
| Parsing | `_scenario_dirs()` | Lists scenario directories in deterministic order. |
| Parsing | `_build_index()` | Stores one lightweight reference per scenario and current-scene anchor. |
| Parsing | `_read_parquet_columns()` | Reads only the trajectory columns used by the dataset. |
| Parsing | `_build_tracks()` | Groups parquet rows into ordered per-agent timelines. |
| Building | `_build_sample()` | Builds one canonical scene-window sample from a lazy reference. |
| Building | `_build_object()` | Converts one valid non-ego track into the canonical object format. |
| Building | `_is_target_agent()` | Determines whether a track is focal or scored. |
| Building | `_ego_state()` | Converts the AV track at the current scene into `ego_state`. |
| Building | `__getitem__()` | Loads and constructs the sample referenced by `samples[index]`. |
| Map | `_build_map_data()` | Creates the canonical map envelope and optionally attaches local geometry. |
| Map | `_has_vector_content()` | Checks whether converted map geometry is non-empty. |
| Map | `_map_center()` | Uses the AV position, then falls back to current agent positions. |
| Map | `_build_local_vector_map()` | Retains nearby lanes and polygons using the configured radius and lane cap. |
| Map | `_load_map_json()` | Loads and caches one scenario map JSON. |
| Map | `_parse_map_json()` | Converts native lanes, crossings, and drivable areas into the common contract. |
| Map | `_centerline_from_boundaries()` | Derives a lane centerline by averaging equally sampled left and right boundaries. |
| Map | `_resample_polyline()` | Interpolates equally spaced points along one lane boundary. |
| Map | `_points_to_xy()` | Converts native point dictionaries into an `[N, 2]` array. |
| Map | `_closed_polygon()` | Closes valid crossing and drivable-area polygons. |
| Map | `_within_radius()` | Tests whether geometry intersects the configured local-map radius. |

The class also inherits the shared sampling and scene-index functions described
in the [data integration contract](data_contract.md).

### Map mapping

Each AV2 scenario includes its own vector-map JSON. The dataset converts this
file into the [common vector-map contract](data_contract.md#map-data); it does
not rasterize the map or prepare model-specific features.

AV2 stores left and right lane boundaries rather than a ready-made lane
centerline. The loader samples both boundaries at equal arc-length positions
and averages corresponding points. This follows the official AV2 centerline
construction and also handles boundaries containing different numbers of
points.

```text
current AV position
→ fall back to mean current target position
→ fall back to mean current object position
→ load and cache the scenario map JSON
→ derive lane centerlines from left and right boundaries
→ retain geometry inside map_radius
→ stop after max_map_polylines lanes
→ return unified lanes and polygons
```

| Argoverse 2 map data | TrajZoo map field |
| --- | --- |
| Lane identifier | Lane `id` |
| Left and right lane boundaries | Derived lane `centerline` |
| `predecessors` and `successors` | Lane topology lists |
| `left_neighbor_id` and `right_neighbor_id` | Left and right lane identifiers |
| `is_intersection` | Lane intersection flag |
| Pedestrian-crossing edges | Closed polygon with type `crosswalk` |
| Drivable-area boundary | Closed polygon with type `drivable_area` |

When `load_map=false`, the dataset does not parse map geometry. When it is
enabled, the converted lanes and polygons are attached to `map_data`; model
preprocessors can subsequently center, rotate, vectorize, or rasterize them.

### Sensors

Argoverse 2 Motion Forecasting contains trajectories and per-scenario vector
maps but does not include camera or LiDAR payloads. Every sample therefore
returns `sensors_data=None`. Sensor data from other Argoverse 2 tasks is not
implicitly joined to forecasting scenarios.

## ETH/UCY

`ETHUCYDataset` reads the prepared five-fold ETH/UCY pedestrian benchmark
directly from its whitespace-delimited trajectory files. Each file is parsed
as one scenario and converted into canonical scene-window samples in metres.

### Fold protocol

The dataset root is already organized for leave-one-scene-out evaluation. The
`fold` parameter selects one prepared directory; it does not dynamically merge
or exclude scenes at runtime.

For example, with `fold=zara1`:

- `zara1/train/` contains the prepared training sequences.
- `zara1/val/` contains the prepared validation sequences.
- `zara1/test/` contains the held-out Zara1 test sequence.

The supported folds are `eth`, `hotel`, `univ`, `zara1`, and `zara2`. To
reproduce results across the complete benchmark, train and evaluate one model
for each fold and average the five fold-level results.

### Commands

Inspect the Zara1 test fold:

```bash
python explore.py \
  --dataset eth_ucy \
  --data_path /path/to/ETH_UCY \
  --dataset.fold zara1 \
  --split test \
  --obs_len 8 \
  --pred_len 12 \
  --viz_mode trajectory
```

Train an LSTM on the prepared Zara1 fold:

```bash
python train.py \
  --dataset eth_ucy \
  --data_path /path/to/ETH_UCY \
  --dataset.fold zara1 \
  --val_split val \
  --obs_len 8 \
  --pred_len 12 \
  --epochs 50 \
  --model lstm \
  --dataloader track \
  --dataloader.shuffle true \
  --device cuda:0 \
  --save_dir checkpoints/lstm_zara1
```

### Agent roles

ETH/UCY contains pedestrians and has no native target/context designation.
Every pedestrian that covers the required consecutive observation and future
lengths uses:

```python
target_agent = True
use_as_past = True
use_as_context = True
```

Pedestrians must have the full observation history and satisfy the selected
future requirement to appear in a sample.

| Item | Description |
| --- | --- |
| Class | `core.data.datasets.single_vehicle.eth_ucy_dataset.ETHUCYDataset` |
| Registry name | `eth_ucy` |
| Alias | `ethucy` |
| Storage | Native text files; samples are materialized when the dataset is initialized |
| Coordinates | World coordinates in metres |
| Sampling rate | 2.5 Hz |
| Official forecasting window | 8 observed points and 12 future points |
| Maps | Not provided |
| Sensors | Not provided |

### Expected directory layout

```text
root/
├── eth/{train,val,test}/*.txt
├── hotel/{train,val,test}/*.txt
├── univ/{train,val,test}/*.txt
├── zara1/{train,val,test}/*.txt
└── zara2/{train,val,test}/*.txt
```

Every row contains:

```text
frame_id pedestrian_id x y
```

### Parameters

Defaults come from
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/eth_ucy.yaml" style="color: #2eaf5d;"><code>eth_ucy.yaml</code></a>.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Root directory containing the five prepared fold directories. |
| `category_mapping` | `eth_ucy` | XML category mapping under `core/data/datasets/mappings/`. |
| `fold` | Required | One of `eth`, `hotel`, `univ`, `zara1`, or `zara2`. |
| `split` | Required | One of `train`, `val`, or `test` inside the selected fold. |
| `obs_len` | `8` | Maximum observation length, including the current point. Duration syntax such as `3.2s` is also accepted. |
| `pred_len` | `12` | Maximum future length. Duration syntax such as `4.8s` is also accepted. |
| `native_fps` | `2.5` | Fixed benchmark frequency; do not change. This dataset does not expose `sample_fps`. |
| `sliding_window` | `1` | Stride between consecutive current-scene anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of source scenarios retained. |
| `sample_seed` | `42` | Seed used for fractional scenario selection. |
| `load_map` | `false` | Must remain false because ETH/UCY provides no vector map. |

`fold` is the only ETH/UCY-specific parameter. The remaining parameters belong
to the common dataset contract.

### Category mapping

ETH/UCY contains only pedestrians. The native label is converted through
`core/data/datasets/mappings/eth_ucy.xml`:

| Native category | Canonical category |
| --- | --- |
| `pedestrian` | `pedestrian` |

### Functions

| Group | Function | Description |
| --- | --- | --- |
| Parsing | `__init__()` | Resolves the fold and split, loads scenarios, and materializes valid windows. |
| Parsing | `_validate_parameters()` | Applies shared validation and rejects map loading. |
| Parsing | `_integer_identifier()` | Strictly parses frame and pedestrian identifiers. |
| Parsing | `_coordinate()` | Strictly parses finite trajectory coordinates. |
| Parsing | `_load_scenario()` | Parses one native trajectory file into an ordered scenario. |
| Timeline | `_complete_frame_timeline()` | Inserts empty scenes for missing native timesteps. |
| Parsing | `_source_sequence()` | Removes the partition suffix from a source filename. |
| Building | `_build_samples()` | Applies the shared window protocol to every parsed scenario. |
| Building | `_build_sample()` | Creates one canonical scene-window sample and its metadata. |
| Building | `_build_object()` | Creates one valid canonical pedestrian object. |
| Building | `__getitem__()` | Returns one prebuilt sample from `samples`. |

The class inherits sequence-length resolution, sampling-rate validation,
fractional selection, scene-window indexing, and dataset-length behavior from
[`BaseDataset`](data_contract.md#basedataset).

### Maps and sensors

ETH/UCY provides pedestrian trajectories only. Every sample returns
`map_data=None`, `sensors_data=None`, and `ego_state=None`.

## Stanford Drone Dataset

`SDDDataset` reads the native Stanford Drone Dataset annotation files without
creating a converted copy. Each `videoN` directory is one scenario, and each
sample is a scene containing all tracks that satisfy the configured
observation and future requirements.

SDD coordinates are bounding-box centers in reference-image pixels. The
dataset does not apply a homography or claim metre-space trajectories, so ADE
and FDE computed directly from these samples are also measured in pixels.

| Item | Description |
| --- | --- |
| Class | `core.data.datasets.single_vehicle.sdd_dataset.SDDDataset` |
| Registry name | `sdd` |
| Aliases | `ssd`, `stanford_drone` |
| Storage | Native annotation text files, one scenario per video |
| Native sampling rate | 30 Hz |
| Default returned rate | 2.5 Hz |
| Default forecasting window | 8 observed points and 12 future points |
| Coordinates | Reference-image pixels |
| Maps | Not provided |
| Sensors | Optional `reference.jpg` path |

### Fold and split protocol

`fold` names the physical scene used for testing. The next scene in the list
below is used for validation, wrapping from `quad` back to `bookstore`. The
remaining six scenes are used for training.

```text
bookstore → coupa → deathCircle → gates → hyang → little → nexus → quad
```

For example, with `fold=bookstore`, the partitions are:

| Split | Physical scenes |
| --- | --- |
| `test` | `bookstore` |
| `val` | `coupa` |
| `train` | `deathCircle`, `gates`, `hyang`, `little`, `nexus`, `quad` |

### Expected directory layout

The configured `root` must point to the directory containing the eight scene
folders:

```text
root/
├── bookstore/
│   ├── video0/
│   │   ├── annotations.txt
│   │   └── reference.jpg       # optional
│   └── video1/
├── coupa/
├── deathCircle/
├── gates/
├── hyang/
├── little/
├── nexus/
└── quad/
```

Every annotation row contains:

```text
track_id x_min y_min x_max y_max frame lost occluded generated label
```

Rows marked `lost=1` are unavailable and excluded. Rows marked `occluded=1`
or `generated=1` remain usable because they still provide a valid bounding
box. Both flags are preserved in object metadata.

### Agent roles

SDD has no native target/context designation. A track is emitted only when it
has the required consecutive observation and future states. Every emitted
object uses:

```python
target_agent = True
use_as_past = True
use_as_context = True
```

Training requires a complete `obs_len` and `pred_len` window. Evaluation
requires all `obs_len` observations and at least one future state.

### Parameters

Defaults come from
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/sdd.yaml" style="color: #2eaf5d;"><code>sdd.yaml</code></a>.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Directory containing the eight physical SDD scene folders. |
| `category_mapping` | `sdd` | XML category mapping under `core/data/datasets/mappings/`. |
| `fold` | Required | Physical scene held out for testing. |
| `split` | Required | One of `train`, `val`, or `test`. |
| `obs_len` | `8` | Maximum observation length, including the current point. Duration syntax is accepted. |
| `pred_len` | `12` | Maximum future length. Duration syntax is accepted. |
| `native_fps` | `30.0` | Fixed frequency of native SDD annotations. |
| `sample_fps` | `2.5` | Frequency returned by the dataset. |
| `sliding_window` | `1` | Stride between anchors on the returned 2.5 Hz timeline. |
| `sample_fraction` | `1.0` | Deterministic fraction of videos retained after split selection. |
| `sample_seed` | `42` | Seed used by `sample_fraction`. |
| `max_scenarios` | `null` | Optional video cap applied after fractional selection. |
| `recording_cache_size` | `2` | Maximum fully parsed videos retained in memory per dataset worker. |
| `load_map` | `false` | Must remain false because SDD provides no vector map. |

### Category mapping

Native labels are converted through `core/data/datasets/mappings/sdd.xml`:

| Native label | Canonical category |
| --- | --- |
| `Pedestrian` | `pedestrian` |
| `Biker` | `cyclist` |
| `Skater` | `other_vru` |
| `Cart`, `Car`, `Bus` | `vehicle` |

The native label remains available as `metadata.raw_class` on every object.

### Lazy indexing and cache

Initialization reads only track identifiers, frame identifiers, and the
`lost` flag to determine valid sample windows. It stores lightweight references
containing the video index, temporal indices, and eligible track identifiers.
Coordinates, bounding boxes, and categories are parsed only when a sample from
that video is requested.

Fully parsed videos are retained in a bounded least-recently-used cache. This
avoids reparsing one video for every consecutive window without keeping every
selected SDD video in memory.

### Functions

| Group | Function | Description |
| --- | --- | --- |
| Configuration | `__init__()` | Resolves the held-out fold, selects videos, initializes the cache, and builds the lazy index. |
| Configuration | `_validate_parameters()` | Applies shared validation and checks SDD-specific split, cache, scenario-cap, and map rules. |
| Configuration | `_resolve_scene()` | Resolves a case-insensitive fold name to its canonical directory name. |
| Configuration | `validation_scene` / `split_scenes` | Determines the physical scenes belonging to each partition. |
| Discovery | `_resolve_video_specs()` | Finds complete video directories and stores lightweight paths and identifiers. |
| Indexing | `_index_track_presence()` | Reads only the track/frame presence needed for sample indexing. |
| Indexing | `_sample_track_ids()` | Determines track availability at an exact or interpolated sampled time. |
| Indexing | `_build_index()` | Builds lightweight references for valid windows. |
| Indexing | `_track_is_eligible()` | Enforces consecutive observation and future requirements. |
| Parsing | `_load_scenario()` | Fully parses and resamples one video on demand. |
| Parsing | `_sample_frame()` | Returns exact annotations or interpolates adjacent native frames. |
| Parsing | `_parse_flag()` | Validates native zero-or-one annotation flags. |
| Cache | `_load_cached_scenario()` | Reuses a parsed video and evicts the least-recently-used entry when required. |
| Building | `_build_sample()` | Constructs one canonical scene sample and optional image reference. |
| Building | `_build_object()` | Constructs one canonical supervised object. |
| Building | `__getitem__()` | Materializes the sample referenced by `samples[index]`. |

Strict numeric parsing comes from `core.utils.conversion`; temporal resampling and
window-index functions are inherited from
[`BaseDataset`](data_contract.md#basedataset).

### Maps, sensors, and ego state

SDD provides neither a vector map nor a designated ego vehicle, so every
sample returns `map_data=None` and `ego_state=None`. If `reference.jpg` exists
for a video, its path is returned as the single entry in
`sensors_data.images`; LiDAR and calibration remain null. If it is absent,
`sensors_data=None`.

## nuScenes

`NuScenesDataset` reads the native nuScenes metadata, trajectories, calibrated
sensor references, ego poses, and vector maps through the official nuScenes
devkit. A native nuScenes scene is an approximately 20-second driving sequence;
its 2 Hz keyframes form the TrajZoo scene timeline.

| Item | Description |
| --- | --- |
| Class | `core.data.datasets.single_vehicle.nuscenes_dataset.NuScenesDataset` |
| Registry name | `nuscenes` |
| Aliases | `nusc`, `nu_scenes` |
| Storage | Native nuScenes tables and sensor files |
| Native and returned rate | 2 Hz |
| Default forecasting window | 10 observed points and 20 future points |
| Coordinates | Global nuScenes coordinates in metres |
| Maps | Native vector maps converted to the canonical map contract |
| Sensors | Six cameras and top LiDAR with calibration |
| Ego state | Current top-LiDAR ego pose |

### Expected directory layout

The configured root is the nuScenes data root into which the metadata and blob
archives were extracted:

```text
root/
├── v1.0-trainval/             # or v1.0-mini / v1.0-test
│   ├── scene.json
│   ├── sample.json
│   ├── sample_annotation.json
│   └── ...
├── samples/
├── sweeps/
└── maps/
    └── expansion/
```

The official devkit must be installed. Sensor files are needed only when they
will be visualized or materialized; trajectory metadata can still be indexed
without loading image or LiDAR contents.

### Splits and versions

The dataset uses the official scene lists and enforces the matching metadata
version:

| Split | Required version |
| --- | --- |
| `train`, `val` | `v1.0-trainval` |
| `mini_train`, `mini_val` | `v1.0-mini` |
| `test` | `v1.0-test` |

When `version=null`, the correct version is selected automatically. An
explicit incompatible version raises an error instead of silently selecting
unrelated scenes. `sample_fraction` and `max_scenarios` operate on complete
scenes after the official split is applied.

### Agent roles

nuScenes has no focal or scored-agent marker. Vehicles, bicycles,
motorcycles, pedestrians, and animals are subject to the split-specific
temporal checks below.

On `train`, `val`, and mini splits:

```python
# Satisfies the observation length and the selected future requirement
target_agent = True
use_as_past = True
use_as_context = True
```

Eligible agents have the full observation history and satisfy the selected
future requirement. Past and future histories stop at the first temporal gap.
Observation-only test agents need only the full observation history and are
marked as targets so models can produce predictions without future ground truth.

### Parameters

Defaults come from
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/nuscenes.yaml" style="color: #2eaf5d;"><code>nuscenes.yaml</code></a>.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Native nuScenes data root. |
| `category_mapping` | `nuscenes` | XML category mapping under `core/data/datasets/mappings/`. |
| `split` | Required | `train`, `val`, `test`, `mini_train`, or `mini_val`. |
| `obs_len` | `10` | Maximum observation length, including current. Duration syntax is accepted. |
| `pred_len` | `20` | Maximum future length. Duration syntax is accepted. |
| `native_fps` | `2.0` | Fixed benchmark frequency; do not change. This dataset does not expose `sample_fps`. |
| `sliding_window` | `1` | Stride between valid keyframe anchors. |
| `sample_fraction` | `1.0` | Deterministic fraction of official split scenes retained. |
| `sample_seed` | `42` | Seed used by `sample_fraction`. |
| `max_scenarios` | `null` | Optional scene cap applied after fractional selection. |
| `load_map` | `false` | Convert and attach the local vector map when enabled. |
| `version` | `null` | Metadata version; null selects the required version automatically. |
| `map_radius` | `150.0` | Radius of the local map query in metres. |
| `max_map_polylines` | `1200` | Maximum retained elements in each converted map layer. |
| `lane_resolution` | `1.0` | Lane-centerline discretization interval in metres. |

### Category mapping

Dynamic native categories are converted through
`core/data/datasets/mappings/nuscenes.xml`:

| Native category | Canonical category |
| --- | --- |
| `vehicle.car`, buses, trucks, trailers, construction and emergency vehicles | `vehicle` |
| `vehicle.bicycle` | `cyclist` |
| `vehicle.motorcycle` | `motorcyclist` |
| `human.pedestrian.*` | `pedestrian` |
| `animal` | `unknown` |

Static objects, barriers, debris, bicycle racks, and traffic cones are not
trajectory agents. The exact native category is preserved in
`metadata.raw_class`.

### Lazy indexing

The devkit loads its metadata tables once. Dataset initialization stores only
scene identity, the ordered keyframe-token list, and each valid current index.
Agent annotations are collected and canonical objects are built only when
`__getitem__()` materializes a window. Image and LiDAR contents are never read
by the dataset class; it returns their paths for optional loading downstream.

### Map conversion

When `load_map=true`, the reader identifies the scene location and queries the
official map API around the current ego position. If ego pose is unavailable,
the current target or context-agent center is used as a fallback.

| nuScenes map layer | Canonical output |
| --- | --- |
| `lane`, `lane_connector` | Lane centerlines |
| Incoming/outgoing lane IDs | Lane predecessors and successors |
| `lane_connector` | Lane with `is_intersection=true` |
| `road_divider`, `lane_divider` | `road_line` polylines |
| `road_segment` | `road_edge` polylines |
| `ped_crossing` | Crosswalk polygons |
| `drivable_area` | Drivable-area polygons |

Topology references are limited to lanes retained in the local map patch. Maps
are cached by location because all scenes use one of a small number of native
city maps.

### Sensors and ego state

`sensors_data.images` follows this fixed order when channels are present:

```text
CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT,
CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT
```

The reader also returns the top-LiDAR path and calibration aligned with the
image list:

- one camera-to-LiDAR transform per returned image;
- one camera-intrinsic matrix per returned image;
- the top-LiDAR-to-world transform.

The current top-LiDAR ego pose supplies global XY position and yaw through
`ego_state`. Sensor payloads remain paths until a dataloader is configured to
materialize them.

### Functions

| Group | Function | Description |
| --- | --- | --- |
| Configuration | `__init__()` | Loads the devkit, resolves the split/version, and builds the lazy index. |
| Configuration | `_validate_parameters()` | Validates shared sampling, split/version, scenario-cap, and map parameters. |
| Configuration | `_default_version()` | Resolves the required metadata version from the split. |
| Configuration | `_load_devkit()` | Instantiates the official nuScenes API. |
| Indexing | `_split_scene_names()` | Loads the official scene names for the selected split. |
| Indexing | `_sample_tokens_for_scene()` | Traverses one scene's ordered keyframe list. |
| Indexing | `_build_index()` | Builds lightweight references for every valid scene window. |
| Trajectories | `_collect_tracks()` | Collects dynamic annotations and timestamps for one window. |
| Trajectories | `_build_object()` | Applies per-agent continuity requirements and builds a canonical object. |
| Trajectories | `_center()` / `_velocity()` | Extracts global position and estimates velocity. |
| Building | `_build_sample()` | Builds one canonical scene sample. |
| Building | `_ego_state()` | Converts the current ego pose. |
| Sensors | `_sensors_data()` | Returns ordered sensor paths and calibration. |
| Sensors | `_sensor_to_ego_matrix()` / `_sensor_to_world_matrix()` | Builds calibrated sensor transforms. |
| Maps | `_build_map_data()` | Builds the canonical local-map envelope. |
| Maps | `_scene_location()` / `_load_map()` | Resolves and caches the native city map. |
| Maps | `_build_local_vector_map()` | Queries and converts all supported local layers. |
| Maps | `_build_map_lanes()` | Converts lane geometry and local topology. |
| Maps | `_build_map_lines()` / `_build_map_polygons()` | Converts line and polygon layers. |
| Maps | `_record_polygons()` / `_line_xy()` | Extracts native geometry from map records. |
| Maps | `_has_vector_content()` / `_map_center()` | Validates map output and selects its query center. |
| Building | `__getitem__()` | Materializes one indexed canonical sample. |

Quaternion and frame transformations come from `core.utils.transformation`; common
XY map conversion comes from `core.utils.map_geometry`; temporal sampling and
window indexing are inherited from
[`BaseDataset`](data_contract.md#basedataset).

## Waymo Open Motion (`WaymoMotionDataset`)

`WaymoMotionDataset` reads official Scenario protobufs directly from TFRecord
shards and returns one canonical TrajZoo sample per scenario. It requires the
Waymo Open Dataset package listed in the repository requirements.

### Expected directory layout

The `root` may contain both official training releases and the scenario-format
validation and testing releases:

```text
root/
├── training/
│   └── training.tfrecord-*              # train_9s
└── scenario/
    ├── training_20s/
    │   └── training_20s.tfrecord-*      # train_20s
    ├── validation/
    │   └── validation.tfrecord-*        # val
    └── testing/
        └── testing.tfrecord-*           # test
```

If `root` already points to the `scenario/` directory, the three scenario-format
splits are resolved from that directory directly.

### Split behavior

Waymo's files do not all represent the same sampling protocol. The dataset
therefore chooses the anchor and targets from the selected split:

| Split | Sample anchors | Prediction targets | Future labels |
| --- | --- | --- | --- |
| `train_9s` | One sample at `current_time_index` | `tracks_to_predict` | Yes |
| `train_20s` | Every valid temporal window | All valid non-SDC agents | Yes |
| `val` | One sample at `current_time_index` | `tracks_to_predict` | Yes |
| `test` | One sample at `current_time_index` | `tracks_to_predict` | No |

For the official-anchor splits, shorter `obs_len` and `pred_len` values crop
the available trajectory around `current_time_index`; they do not create extra
anchors. `sliding_window` controls only the spacing of `train_20s` windows and
must remain `1` for the other splits.

### Agent roles

The SDC track is returned as `ego_state` and is not duplicated in `objects`.
Every other emitted track has a valid current state and the configured
consecutive observation history:

```python
# Selected for prediction and, when labels exist, has the required future
target_agent = True
use_as_past = True
use_as_context = True

# Valid observed agent not selected for supervision
target_agent = False
use_as_past = True
use_as_context = True
```

The official splits use `tracks_to_predict` exactly. The `train_20s` release
has no target list, so each non-SDC agent with the full observation history and
enough future states for the selected policy becomes a target. On the
annotated official splits, target and context roles still come from Waymo.
Every emitted track must have the full observation history and satisfy the
selected future requirement. The annotation-free test split requires only the
full observation history.

### Parameters

Defaults come from
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/waymo.yaml" style="color: #2eaf5d;"><code>waymo.yaml</code></a>.

| Parameter | Default | Description |
| --- | ---: | --- |
| `root` | Required | Root containing the native Waymo TFRecord directories. |
| `category_mapping` | `waymo` | XML category mapping under `core/data/datasets/mappings/`. |
| `split` | Required | `train_9s`, `train_20s`, `val`, or `test`. |
| `obs_len` | `10` | Maximum observation length, including current. Duration syntax is accepted. |
| `pred_len` | `20` | Maximum future length. Duration syntax is accepted. |
| `native_fps` | `10.0` | Fixed benchmark frequency; do not change. This dataset does not expose `sample_fps`. |
| `sliding_window` | `1` | Stride between `train_20s` temporal windows; must be `1` for other splits. |
| `sample_fraction` | `1.0` | Deterministic fraction of scenario records retained. |
| `sample_seed` | `42` | Seed used by `sample_fraction`. |
| `max_scenarios` | `null` | Optional cap on retained scenario records. |
| `load_map` | `false` | Convert and attach the scenario's vector-map features. |
| `scenario_cache_size` | `8` | Maximum parsed Scenario protobufs retained for repeated access. |

### Category mapping

Native object types are converted through `core/data/datasets/mappings/waymo.xml`:

| Native type | Canonical category |
| --- | --- |
| `VEHICLE` | `vehicle` |
| `PEDESTRIAN` | `pedestrian` |
| `CYCLIST` | `cyclist` |
| `OTHER`, `UNSET` | `unknown` |

The native type remains available in `metadata.raw_class`.

### Lazy indexing

Dataset initialization scans the TFRecord shards and parses each Scenario once
to obtain its ID, temporal length, and official anchor. The resulting index
stores only shard offsets and lightweight references: one reference for an
official split, or one per valid `train_20s` window. Scenario protobufs are
loaded on demand afterward; a bounded LRU cache supports repeated access
without allowing parsed scenarios to grow unbounded in memory.

### Map conversion

When `load_map=true`, map features embedded in the Scenario proto are converted
to the common global-frame vector-map contract:

| Waymo map feature | Canonical output |
| --- | --- |
| Lane polyline | Lane centerline |
| Entry and exit lanes | Predecessors and successors |
| Left and right neighbors | Adjacent lane identifiers |
| Crosswalk | Crosswalk polygon |
| Road line | `road_line` polyline |
| Road edge | `road_edge` polyline |
| Stop-sign lane association | `has_traffic_control=true` |

Topology references are limited to lanes retained in the returned map. Dynamic
traffic-light states are intentionally not included. Speed bumps and driveways
are also outside the current common map contract.

### Sensors and ego state

The Waymo Motion TFRecords used by this reader do not contain synchronized raw
camera or LiDAR payloads, so `sensors_data=None`. The valid SDC state at the
official anchor supplies global XY position, heading, and velocity in
`ego_state`.

### Functions

| Group | Function | Description |
| --- | --- | --- |
| TFRecord | `iter_tfrecord_offsets()` | Scans record headers and yields random-access offsets. |
| TFRecord | `read_tfrecord_record()` | Reads one serialized Scenario payload at an offset. |
| Configuration | `__init__()` | Resolves the split, initializes the cache, and builds the temporal index. |
| Configuration | `_validate_parameters()` | Validates shared sampling, split, and cache requirements. |
| Indexing | `_split_dir()` / `_resolve_tfrecord_paths()` | Resolves the selected native TFRecord shards. |
| Indexing | `_build_index()` | Builds lightweight references for general or official temporal anchors. |
| Loading | `_load_scenario()` | Lazily parses and caches one Scenario protobuf. |
| Targets | `_target_track_indices()` | Reads the official `tracks_to_predict` indices. |
| Targets | `_valid_target_indices()` | Selects valid non-SDC targets at general temporal anchors. |
| Trajectories | `_consecutive_past_indices()` | Finds the valid history suffix for one track. |
| Trajectories | `_build_object()` | Builds one canonical agent and applies target eligibility. |
| Building | `_build_sample()` | Builds the canonical sample at one indexed anchor. |
| Building | `_ego_state()` | Converts the current indexed SDC state. |
| Maps | `_primary_lane_neighbor()` | Selects the longest-overlap adjacent lane. |
| Maps | `_stop_control_lane_ids()` | Collects static stop-sign lane associations. |
| Maps | `_build_map_data()` | Converts supported Scenario map features. |
| Building | `__getitem__()` | Materializes one indexed canonical sample. |

## LevelX datasets (`LevelXDataset`, `HighDDataset`, `HetroDDataset`)

These three native readers share one recording-based implementation in
`core/data/datasets/single_vehicle/levelx_dataset.py`:

| Class | Native datasets | Trajectories | Vector map |
| --- | --- | --- | --- |
| `LevelXDataset` | inD, rounD, uniD, exiD | Position, heading, velocity, acceleration | Lanelet2 |
| `HighDDataset` | highD | Position, inferred heading, velocity, acceleration | Not provided |
| `HetroDDataset` | hetroD automated recordings | Position, heading, velocity, acceleration | Lanelet2 |

`LevelXDataset` provides the shared recording discovery, splitting, lazy
indexing, temporal resampling, object construction, CSV cache, and Lanelet2
conversion. `HighDDataset` overrides the highD CSV schema and disables maps.
`HetroDDataset` selects the automated hetroD release directory while reusing
the LevelX trajectory and map formats.

### Expected directory layouts

LevelX and highD use recording quartets:

```text
root/
├── data/
│   ├── 00_recordingMeta.csv
│   ├── 00_tracksMeta.csv
│   └── 00_tracks.csv
└── maps/                       # LevelX only; optional when load_map=false
    └── **/*.osm
```

hetroD accepts either the release directory itself or its immediate parent:

```text
root/
└── hetroD-dataset-v1.0-without-Loc2/
    ├── data/01_automated_processing/
    │   ├── *_recordingMeta.csv
    │   ├── *_tracksMeta.csv
    │   └── *_tracks.csv
    └── maps/                   # required only when load_map=true
```

### Splitting and sampling

The native releases do not provide independent training, validation, and test
directories. Recordings are shuffled with `split_seed` and assigned according
to `split_ratios`, whose order is `[train, validation, test]`. Every temporal
window from one recording remains in the same partition, preventing overlap
between splits.

`sample_fraction` is applied after partitioning and retains a deterministic
fraction of recordings. It does not redefine the split ratios. `sliding_window`
then controls the distance between sample anchors inside each retained
recording.

HighD is fixed at 25 Hz. LevelX and hetroD read the native frequency from each
recording's metadata; this supports hetroD recordings at either 25 or 30 Hz.
All three return 2.5 Hz trajectories by default and use the shared interpolation
rules from `BaseDataset`.

### Parameters

Defaults are defined in
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/levelx.yaml" style="color: #2eaf5d;"><code>levelx.yaml</code></a>,
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/highd.yaml" style="color: #2eaf5d;"><code>highd.yaml</code></a>, and
<a href="https://github.com/AV-Lab/Trajectory_Prediction_Models_Zoo/blob/main/core/training/registry/specs/datasets/hetrod.yaml" style="color: #2eaf5d;"><code>hetrod.yaml</code></a>.

| Parameter | Default | Applies to | Description |
| --- | ---: | --- | --- |
| `root` | Required | All | Native dataset or release root. |
| `category_mapping` | Dataset name | All | XML category mapping under `core/data/datasets/mappings/`. |
| `split` | Required | All | Recording-level `train`, `val`, or `test` partition. |
| `obs_len` | `8` | All | Maximum observation length, including the current state. Duration syntax is accepted. |
| `pred_len` | `12` | All | Maximum future length. Duration syntax is accepted. |
| `native_fps` | Metadata / `25.0` for highD | All | Native recording frequency. |
| `sample_fps` | `2.5` | All | Frequency returned by the dataset. |
| `split_seed` | `42` | All | Seed used to partition recordings. |
| `split_ratios` | `[0.7, 0.15, 0.15]` | All | Train, validation, and test recording fractions. |
| `recording_cache_size` | `2` | All | Maximum parsed recording CSVs retained in memory. |
| `sliding_window` | `1` | All | Stride between sample anchors on the resampled timeline. |
| `sample_fraction` | `1.0` | All | Deterministic fraction of selected recordings retained. |
| `sample_seed` | `42` | All | Seed used by `sample_fraction`. |
| `load_map` | `false` | All | Enables Lanelet2 conversion for LevelX and hetroD; highD rejects `true`. |
| `map_connection_tolerance` | `1.0` | LevelX, hetroD | Endpoint distance used to infer lane connectivity. |
| `scene_origins` | Dataset configuration | LevelX | Per-recording coordinate corrections required by selected inD and rounD maps. |

`recording_cache_size` exists because one large recording CSV supplies many
consecutive training windows. Without the cache, the complete CSV would be
parsed again for every window. The recording cache is bounded and independent
from the map cache: parsed maps are reused by map path and coordinate origin.

### Agent roles and categories

The LevelX-family releases have no native target/context designation. Every
emitted object must contain the full consecutive `obs_len` observations and
enough consecutive future states for the selected policy. Training requires
`pred_len` future states, and evaluation accepts any nonempty future prefix
up to `pred_len`. Every emitted object uses `target_agent=true`,
`use_as_past=true`, and `use_as_context=true`.

Categories are mapped through `levelx.xml`, `highd.xml`, or `hetrod.xml`.
LevelX and hetroD preserve vehicles, pedestrians, cyclists, and motorcyclists;
highD contains only cars and trucks, both mapped to `vehicle`. Native labels
remain available in `metadata.raw_class`.

### Functions

| Group | Class | Function | Description |
| --- | --- | --- | --- |
| Configuration | Shared | `_initialize_recording_dataset()` | Stores the common sampling, split, cache, and dataset fields. |
| Configuration | Shared | `_validate_recording_parameters()` | Validates shared trajectory, split, ratio, and cache parameters. |
| Configuration | LevelX | `_detect_variant()` | Identifies inD, rounD, uniD, or exiD from the root directory. |
| Configuration | LevelX | `_validate_parameters()` | Adds map and scene-origin validation. |
| Configuration | Shared | `_prepare_map_sources()` | Indexes scene origins and scans available maps once. |
| Indexing | Shared | `_index_recordings()` | Discovers, partitions, subsamples, and indexes recordings. |
| Indexing | Shared | `_discover_recordings()` | Collects complete recording CSV groups and lightweight metadata. |
| Indexing | Shared | `_partition_recordings()` | Applies deterministic recording-level splits. |
| Indexing | Shared | `_build_sample_references()` | Builds lazy references for valid temporal anchors. |
| CSV parsing | Shared | `_read_single_row()` / `_read_rows()` | Reads native recording and track metadata CSVs. |
| CSV parsing | LevelX/hetroD | `_parse_track_metadata()` / `_parse_track_state()` | Normalizes the common LevelX CSV schema. |
| CSV parsing | highD | `_parse_track_metadata()` / `_parse_track_state()` | Normalizes highD dimensions, centers, inferred headings, and acceleration. |
| Trajectories | Shared | `_recording_fps()` / `_recording_sample_times()` | Resolves each recording's native and returned timelines. |
| Trajectories | Shared | `_load_recording_tracks()` | Lazily parses one recording and manages the bounded LRU cache. |
| Trajectories | Shared | `_states_at()` | Interpolates position, heading, velocity, and acceleration. |
| Building | Shared | `_build_object()` | Creates one canonical object with role flags and trajectories. |
| Building | Shared | `__getitem__()` | Materializes one canonical scene window. |
| hetroD | hetroD | `_find_native_release()` | Resolves the direct or immediately nested automated release. |
| Maps | LevelX/hetroD | `_find_map_path()` | Selects the recording's pre-indexed Lanelet2 file. |
| Maps | LevelX/hetroD | `_parse_lanelet_map()` | Converts Lanelet2 boundaries, lanes, crosswalks, and topology. |
| Maps | LevelX/hetroD | `_connect_lanelets()` | Builds topology using temporary boundary and spatial indices. |

### Maps, sensors, and ego state

LevelX and hetroD convert Lanelet2 OSM files to the canonical vector-map
contract. Map paths and scene origins are resolved during dataset
initialization; geometry is parsed lazily and cached. HighD always returns
`map_data=None`.

These trajectory releases do not provide synchronized sensor payloads or a
designated ego vehicle. All three readers return `sensors_data=None` and
`ego_state=None`.

## Excluded datasets

V2V4Real is excluded from TrajZoo's supported datasets. Our audit found
temporal annotation jitter and disagreement between corresponding vehicle
annotations after applying the supplied poses. The contributions of pose,
timing and object annotation errors remain unresolved, and the repair pilot
did not establish reliable corrected ground truth for trajectory prediction
and uncertainty calibration. Original data, checkpoints and diagnostic outputs
are preserved outside supported training and evaluation workflows.
