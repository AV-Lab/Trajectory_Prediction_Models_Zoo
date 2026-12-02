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

Native datasets select their mapping through dataset configuration or their
dataset identity. For example, `argoverse1.yaml` defines:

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

Mappings are case-sensitive. Every dataset category must have an explicit XML
entry. Missing files or categories raise an error; `unknown` is used only when
the XML explicitly requests it.
