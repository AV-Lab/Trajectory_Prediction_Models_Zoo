# Supported Datasets

TrajZoo ships native dataset classes (`data/datasets/`) for the major
autonomous-driving trajectory prediction benchmarks:

| Dataset | Class | Notes |
|---|---|---|
| **nuScenes** | `nuscenes_dataset.py` | Large-scale AV benchmark with HD maps |
| **Waymo Open Motion** | `waymo_dataset.py` | Large-scale multi-agent scenarios |
| **Argoverse 1** | `argoverse1_dataset.py` | Vector map + trajectory forecasting |
| **Argoverse 2** | `argoverse2_dataset.py` | Successor to Argoverse 1, larger scale |
| **ETH/UCY** | `eth_ucy_dataset.py` | Classic pedestrian trajectory benchmark |
| **highD** | `highd_dataset.py` | Highway drone-view vehicle trajectories |
| **levelX** | `levelx_dataset.py` | Family of drone-view datasets (highD, inD, etc.) |
| **HeTROD** | `hetrod_dataset.py` | Heterogeneous traffic trajectories |
| **SDD** (Stanford Drone Dataset) | `sdd_dataset.py` | Aerial pedestrian/cyclist trajectories |
| **TrajZoo generic format** | `trajzoo_dataset.py` | Unified format used by custom converters |

Each dataset class is paired with a **dataloader** (`data/dataloaders/`):

- `scene_loader.py` — scene-centric batching (all agents in a scene together)
- `track_loader.py` — track-centric batching (one agent trajectory at a time)
- `mtp_go_scene_loader.py` — specialized loader for the MTP-GO pipeline

## Label mappings

For datasets with heterogeneous label taxonomies, XML mapping files under
`data/datasets/mappings/` normalize categories to a common schema:

- `highd.xml`, `levelx.xml`, `hetrod.xml`, `emt.xml`

Category definitions live in `data/datasets/categories.py`.

## Registry specs

Every dataset also has a corresponding YAML spec in
`training/registry/specs/datasets/`, which is what you reference by name
(e.g. `--dataset nuscenes`) when training — see
[Training Registry](../training/registry.md) for how these compose into a
full pipeline.

## Adding a dataset you don't see here

If your dataset isn't natively supported, don't write a new `Dataset` class —
convert it into TrajZoo's generic format instead. See
[Custom Dataset Converters](converters.md).
