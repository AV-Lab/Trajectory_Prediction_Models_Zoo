# Available dataset converters

Converters translate a raw dataset into the annotated `trajzoo_v1` format
consumed by `TrajZooDataset`. The expected output schema and temporal rules are
defined in the [data integration contract](data_contract.md#custom-converter-and-trajzoodataset).

Every converter writes top-level `coordinate_frame` and `coordinate_units`
metadata: OPV2V, DeepAccident and V2V4Real declare `world`/`meters`; EMT declares
`image`/`pixels`. These fields describe the converter's output, not a shared
geographic origin or an additional coordinate transformation.

## OPV2V converter

`convert/OPV2V/convert_opv2v.py` converts the native `train`, `validate`, and
`test` directories. OPV2V is cooperative: every CAV has its own ego pose,
cameras, LiDAR, and observations. The converter therefore creates one TrajZoo
scenario per CAV while retaining the shared world coordinate frame.

The converter:

- derives timestamps from numeric frame identifiers, so missing frames are not
  compressed in time;
- converts speeds from kilometres per hour to metres per second;
- maps native categories to canonical TrajZoo categories and preserves the
  original category in `metadata.raw_class`;
- stores camera and LiDAR paths with their calibration matrices;
- converts OPV2V box half-extents to full dimensions; and
- converts the local box-center offset to a world-frame geometric center, using
  the TrajZoo 3D box convention `[center_x, center_y, center_z, length, width,
  height]`.

For training, objects are accumulated independently at every frame in CAV
order:

1. Keep all objects observed by CAV1.
2. From CAV2, keep only objects that CAV1 did not observe in that frame.
3. From CAV3, keep only objects that neither CAV1 nor CAV2 observed.
4. Continue the same way for every remaining CAV.

The global object ID determines whether two observations represent the same
physical object. This produces one copy of each object while retaining agents
visible only to later CAVs. Validation and test retain every CAV observation
for faithful exploration and evaluation. Deduplication is never carried across
different frames.

Run the converter from the repository root:

```bash
python -m convert.OPV2V.convert_opv2v \
  /path/to/OPV2V \
  --splits train validate test
```

Output is written to `convert/OPV2V/converted/<split>.pkl`.

OPV2V was simulated at 20 FPS and saved at 10 FPS: frame IDs normally advance
by two. The historical converter divides frame-ID differences by `fps=10`,
so its timestamps advance by 0.2 seconds while saved samples are 0.1 seconds
apart. Default reading preserves that historical output. The opt-in
`TrajZooDataset.common_coordinates=True` path recognizes this exact pattern
and corrects timestamps in memory, while rejecting missing saved timesteps.
The [OpenCDA recorder](https://github.com/ucla-mobility/OpenCDA/blob/main/opencda/core/common/data_dumper.py)
documents saving every second tick at 10 Hz. CARLA world axes also require a
Y reflection for common coordinates; the stored converter files remain native.

## DeepAccident converter

`convert/DeepAccident/convert_deepaccident.py` converts the annotated `train`
and `valid` directories. Each recording may contain observations from
`ego_vehicle`, `ego_vehicle_behind`, `other_vehicle`, and
`other_vehicle_behind`. Each observing agent becomes a separate TrajZoo
scenario with its own ego state and sensor references.

DeepAccident object positions are expressed in the observing LiDAR frame. The
default converter retains the release's legacy heading and velocity treatment:

- projects object positions and label features with
  `ego_to_world @ lidar_to_ego`, using the labelled ego pose as a fallback;
- preserves the dataset's numeric frame spacing when constructing timestamps;
- negates label yaw and label Y velocity before the legacy world projection;
- retains the labelled ego velocity;
- stores LiDAR and camera paths, LiDAR-to-world transforms, camera-to-LiDAR
  transforms, and camera intrinsics;
- maps native categories and preserves each original label in
  `metadata.raw_class`; and
- stores the raw 3D label Z as the geometric box-center Z, with full length,
  width, and height.

Training observations follow the same ordered accumulation rule: keep every
object from the first observing vehicle, then keep only previously unseen
object IDs from each subsequent vehicle. The set of seen IDs is reset for every
frame. Validation retains all observations. The native test release has no
trajectory annotations and is therefore not converted into the annotated
`trajzoo_v1` training format.

Run the converter from the repository root:

```bash
python -m convert.DeepAccident.convert_deepaccident \
  /path/to/DeepAccident \
  --splits train valid
```

Output defaults to `convert/DeepAccident/converted/<split>.pkl`. Use
`--output_dir /path/to/output` to select another directory.

The opt-in `TrajZooDataset.common_coordinates=True` path repairs these legacy
features in memory before forming trajectory windows. For stored LiDAR-to-world
transform `T`, let `A = T[:2, :2]` and `E = atan2(T[1, 0], T[0, 0])`. The existing
converter writes heading `H = E - raw_yaw`; the common path recovers the local
box yaw and projects its forward direction through `A`. Released object label
velocities rotate the world velocity by that local box yaw. The common path
undoes the converter's projection with the full inverse of `A`, undoes the
label Y sign, and then undoes the label yaw rotation. It finally reflects
world Y for positions, headings, velocities, ego state, and sensor-to-world
calibration. Ego velocity is already stored directly in world coordinates and
requires only the world Y reflection. Box dimensions and the box schema are
preserved.

This interpretation was checked against actual `train` and `valid` source
files. Physically named FrontLeft camera mounts have negative LiDAR Y and
FrontRight mounts positive LiDAR Y; their proper LiDAR-to-world rotations
preserve the [CARLA X-forward, Y-right, Z-up axes](https://carla.readthedocs.io/en/latest/coordinates/).
This establishes the required reflection independently of heading agreement.
The [release's converter](https://github.com/tianqi-wang1996/DeepAccident/blob/main/tools/data_converter/carla_converter.py)
also documents the selective label yaw and velocity sign changes.
An independent training check covered 58,993 moving observations from 40 agent
recordings, including sensor tilts up to 9.39 degrees. Recovered heading versus
central displacement had median error 0.00146 radians; recovered velocity
versus central displacement had median error 0.0360 m/s (90th percentile
0.256 m/s). These residuals include acceleration and annotation noise.

Common reading requires each scene's stored `lidar_to_world` calibration and
each velocity-bearing object's stored heading. Missing calibration, missing
required heading, and singular XY projection produce a clear error; those
files must be reconverted with calibration available. Default reading and
existing converted files remain unchanged.

## V2V4Real converter

`convert/V2V4Real/convert_v2v4real.py` converts the native `train` and `test`
directories. Every recording contains two synchronized CAVs. Each CAV becomes
an independent TrajZoo scenario with its own ego trajectory and LiDAR stream.

The released annotations store object boxes in the local CAV/LiDAR frame. The
converter:

- transforms object centers and headings into the shared world frame;
- uses the raw box Z as geometric center Z and converts half-extents to full
  length, width, and height;
- derives timestamps from numeric frame identifiers at the dataset's fixed
  native frequency of 10 FPS;
- estimates ego and object velocities from consecutive world positions;
- maps native categories to canonical TrajZoo categories while preserving the
  original category in `metadata.raw_class`; and
- stores each CAV's LiDAR path and LiDAR-to-world transform.

The existing converter output is already metric and right-handed. Its native
world origin remains specific to the driving route. With
`common_coordinates: true`, `TrajZooDataset` preserves its positions, velocity
vectors and LiDAR-to-world matrices and enforces heading radians measured
counter-clockwise from +X, wrapped to `[-pi, pi)`. It does not reflect Y. The
[original paper, Section 3.2](https://openaccess.thecvf.com/content/CVPR2023/papers/Xu_V2V4Real_A_Real-World_Large-Scale_Dataset_for_Vehicle-to-Vehicle_Cooperative_Perception_CVPR_2023_paper.pdf)
describes labels in each vehicle's LiDAR frame and a shared HDMap frame whose
origin is the initial Tesla frame for that driving route. The local release
stores `lidar_pose` and `true_ego_pos` as 4x4 matrices; the converter uses those
matrices directly. The [official codebase](https://github.com/ucla-mobility/V2V4Real)
reuses OpenCOOD's transform code: its inherited "CARLA world" docstring alone
does not establish the real dataset's handedness.

A read-only audit on 2026-10-05 verified the physical orientation using GPS,
rather than heading-versus-displacement agreement. Across 564 sampled YAML
frames from 22 recording/split entries (13 distinct recording names), every
fit from GPS-derived east/north displacement to world XY preserved orientation.
The 18 entries with sufficient motion in both planar directions had positive
fit determinants of 0.9707–1.0235 and RMS position residuals of 0.025–0.688 m.
For `train/testoutput_CAV_data_2022-03-15-09-54-40_1`, world XY closely followed
east/north over spans of 181 m and 982 m; its fit determinant was 0.9955 and RMS
residual 0.153 m. A separate 52-frame check in that recording found world Z
increasing with GPS altitude (correlation 0.983 over a 6.61 m altitude span).
Sampled pose rotations had determinant approximately +1, preserving the source
LiDAR frame's orientation. Four training recordings omit GPS, so those do not
provide independent GPS evidence; they retain the same proper-matrix format.
These findings support identity conversion for this released format. A smoke
check through `convert_scenario` and `TrajZooDataset` used eight consecutive raw
frames from each CAV in `valid/testoutput_CAV_data_2022-03-15-10-29-43_3` and
produced eight sample windows containing 40 agent windows. Enabled and default
outputs retained identical trajectories, velocities, ego states and sensor
calibration; the converted pickle remained unchanged.

Training objects are accumulated per frame. The first CAV retains every object.
For the second CAV, `ass_id` identifies observations associated with an object
already retained from the first CAV; those duplicates are removed. Objects
without a valid association remain in the second CAV scenario, even when their
local dictionary ID happens to match an unrelated first-CAV object. Test data
retains every observation from both CAVs.

Run the converter from the repository root:

```bash
python -m convert.V2V4Real.convert_v2v4real \
  /path/to/V2V4Real \
  --splits train test
```

Output defaults to `convert/V2V4Real/converted/<split>.pkl`. Use
`--output_dir /path/to/output` to select another directory.

## EMT converter

`convert/EMT/convert_emt.py` converts EMT's `train` and `test` video lists from
`metadata.txt`. EMT is recorded by a fixed camera, so each video becomes one
TrajZoo scenario and each video frame becomes one scene.

EMT trajectories remain in image coordinates rather than metric world
coordinates. The converter:

- converts each `[x1, y1, x2, y2]` annotation into a pixel-space center and a
  `[center_x, center_y, width, height]` box;
- derives timestamps from numeric frame identifiers at EMT's fixed native
  frequency of 10 FPS;
- maps native categories to canonical TrajZoo categories and preserves the raw
  category in `metadata.raw_class`; and
- stores the corresponding camera image path for every scene.

EMT has no ego trajectory, vector map, camera calibration, heading, or supplied
velocity. These fields therefore remain `None`. Every annotated track is
initially eligible as a target and context agent; `TrajZooDataset` later applies
the configured observation and prediction length requirements.

Run the converter from the repository root, passing the directory that contains
`metadata.txt`, `frames/`, and `annotations/`:

```bash
python -m convert.EMT.convert_emt \
  /path/to/emt-dataset/data \
  --splits train test
```

Output defaults to `convert/EMT/converted/<split>.pkl`. Use
`--output_dir /path/to/output` to select another directory.

## Loading converted data

Load a converted split through the generic dataset reader:

```bash
python explore.py \
  --dataset trajzoo_dataset \
  --data_path convert/OPV2V/converted \
  --split test \
  --obs_len 20 \
  --pred_len 30 \
  --viz_mode lidar
```
