# Prepared dataset views

`prepared_dataset` loads a fixed dataset descriptor independently of its
preparation tool. A bundle path resolves `<split>.dataset.json`; a direct JSON
path is also accepted when the requested split matches the descriptor's `view`.
Relative source roots and archive paths resolve against the descriptor directory.
Its implementation is `core/data/datasets/prepared_dataset.py`.

The version-1 descriptor has kind `trajzoo_dataset_view` and contains:

| Field | Meaning |
|---|---|
| `view` | Named view, such as `train`, `heldout`, or `valid` |
| `selection_id` | Source inventory and explicit included-group membership |
| `view_id` | Selection plus the resolved input contract and extraction settings |
| `input_contract` | Physical coordinates, horizons, and returned sampling FPS |
| `extraction` | Fixed reader settings, including minimum lengths, stride, and map loading |
| `storage` | Native reader configuration or scene-archive path and SHA-256 checksum |
| `capabilities` | Map-loading availability and sensor-reference properties |

Source-backed storage currently supports exactly one native reader. Its complete
inventory is checked before group filtering and window extraction. Training does
not derive a complement or interpret the sampling seed. Source locations are
excluded from semantic view identity and can be updated after relocation, provided
the inventory still matches.

Archive-backed storage reads prepared canonical windows directly. It performs
neither resampling, coordinate conversion, nor another window extraction. It
checks the artifact checksum, physical contract, source identity, and membership.
Source-backed and archive-backed views expose the same scene interface, including
`source_group_id`, context agents, futures, ego state, maps, and sensor references.

New scene archives use schema 3 without a scoring-target table. Existing schema-2
scene archives remain readable; their target tables are ignored by generic data
loading. XY-only cluster-subset PKLs are a different format.

Descriptor map availability means map loading was enabled; individual scenes may
still lack maps. Scene archives separately record actual coverage. Sensor files
are not embedded. No sampling or calibration package is required to load a view.
