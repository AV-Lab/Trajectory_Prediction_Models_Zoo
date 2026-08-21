# Available dataset converters

Converters translate a raw dataset into the annotated `trajzoo_v1` format
consumed by `TrajZooDataset`. The expected output schema and temporal rules are
defined in the [data integration contract](data_contract.md#custom-converter-and-trajzoodataset).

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

## DeepAccident converter

`convert/DeepAccident/convert_deepaccident.py` converts the annotated `train`
and `valid` directories. Each recording may contain observations from
`ego_vehicle`, `ego_vehicle_behind`, `other_vehicle`, and
`other_vehicle_behind`. Each observing agent becomes a separate TrajZoo
scenario with its own ego state and sensor references.

DeepAccident labels are expressed in the observing LiDAR frame. The converter:

- transforms object positions, headings, and velocities into the world frame
  using `ego_to_world @ lidar_to_ego`, with the labelled ego pose as a fallback;
- preserves the dataset's numeric frame spacing when constructing timestamps;
- applies the native-to-TrajZoo yaw and Y-velocity sign convention;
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
