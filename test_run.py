import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2
from collections import Counter

path = "sample.tfrecord"

ds = tf.data.TFRecordDataset(path)
type_counter = Counter()
n_scenarios = 0

for raw in ds:
    scenario = scenario_pb2.Scenario()
    scenario.ParseFromString(raw.numpy())
    n_scenarios += 1

    for track in scenario.tracks:
        raw_name = scenario_pb2.Track.ObjectType.Name(track.object_type)
        type_counter[raw_name] += 1

print(f"Scenarios: {n_scenarios}")
print("Object types:", type_counter)
