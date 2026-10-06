# Category mapping

TrajZoo converts dataset-specific category names into a shared vocabulary.
The original category is preserved in `metadata.raw_class`, while the mapped
category is stored in `agent_class`.

## Categories

| Category | Examples |
| --- | --- |
| `vehicle` | Car, van, bus, truck |
| `pedestrian` | Pedestrian, person |
| `cyclist` | Bicycle, cyclist |
| `motorcyclist` | Motorcycle, motorcyclist |
| `other_vru` | Skater and other vulnerable road users |
| `unknown` | A class that cannot be identified more precisely |

## Mapping file

Each dataset has one XML file:

```text
core/data/datasets/mappings/<dataset_name>.xml
```

Example:

```xml
<class_mapping dataset="example">
  <class raw="Car" canonical="vehicle"/>
  <class raw="Person" canonical="pedestrian"/>
</class_mapping>
```

## How it works

Category mapping is implemented by `to_canonical()` in
`core/utils/categories.py`. The function receives a raw category and a mapping name,
then reads `core/data/datasets/mappings/<mapping_name>.xml`.

Every native dataset receives `category_mapping` from its dataset YAML and uses
that value when it builds an object. For example, `argoverse1.yaml` defines:

```yaml
category_mapping: {type: str, default: argoverse1}
```

`Argoverse1Dataset` then uses the configured mapping:

```python
from core.utils.categories import to_canonical

raw_class = track["object_type"]

obj = {
    "agent_class": to_canonical(raw_class, self.category_mapping),
    "metadata": {"raw_class": raw_class},
}
```

For converted datasets, the converter is responsible for the category mapping.
It stores the source dataset name in the top-level `dataset` field of the
TrajZoo pickle so the matching XML mapping can be identified consistently.

```python
self.dataset_name = self.data["dataset"]

obj = {
    "agent_class": to_canonical(raw_class, self.dataset_name),
    "metadata": {"raw_class": raw_class},
}
```

Mappings are case-sensitive. Every dataset category must have an explicit XML
entry. Missing files or categories raise an error; `unknown` is used only when
the XML explicitly requests it.
