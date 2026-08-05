"""Lane preprocessing for mmTransformer."""

import torch

from .vector_map import VectorMapPreprocessor


class MMTransformerMapPreprocessor(VectorMapPreprocessor):
    """Convert the unified vector map to fixed-length target-local lane points.

    The unified map contract does not guarantee all semantic attributes used by
    the private mmTransformer training data. Geometry and available layer type
    are preserved; unavailable intersection, turn, and traffic-control values
    are represented as zero rather than inferred.
    """

    def __init__(
        self,
        max_lanes,
        points_per_lane,
        vector_spacing_m,
        front_radius_m,
        side_back_radius_m,
        rotate_to_target_heading,
    ):
        """Initialize lane limits and the shared vector-map crop."""
        self.max_lanes = int(max_lanes)
        self.points_per_lane = int(points_per_lane)
        super().__init__(
            max_vectors=self.points_per_lane - 1,
            max_polylines=self.max_lanes,
            vector_spacing_m=vector_spacing_m,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
            include_agent_polylines=False,
            rotate_to_target_heading=rotate_to_target_heading,
        )

    def _validate_parameters(self):
        """Validate mmTransformer lane tensor dimensions."""
        super()._validate_parameters()
        if self.max_lanes <= 0 or self.points_per_lane < 2:
            raise ValueError("max_lanes must be positive and points_per_lane >= 2.")

    def process_sample(self, sample, objects=None, **kwargs):
        """Return lane points ``[N,L,P,5]`` and their masks."""
        output = super().process_sample(
            sample,
            objects=objects,
            include_agent_polylines=False,
            **kwargs,
        )
        if self.rotate_to_target_heading:
            vectors = output["map_vectors"].clone()
            for offset in (0, 2):
                x = vectors[..., offset].clone()
                y = vectors[..., offset + 1].clone()
                vectors[..., offset] = -y
                vectors[..., offset + 1] = x
            output["map_vectors"] = vectors
        targets = output["map_vectors"].size(0)
        lanes = torch.zeros(targets, self.max_lanes, self.points_per_lane, 5)
        point_mask = torch.zeros(
            targets, self.max_lanes, self.points_per_lane, dtype=torch.bool
        )
        lane_mask = torch.zeros(targets, self.max_lanes, dtype=torch.bool)
        for target in range(targets):
            write_index = 0
            for polyline in range(output["map_vectors"].size(1)):
                if write_index >= self.max_lanes:
                    break
                if not output["polyline_mask"][target, polyline]:
                    continue
                if output["polyline_layers"][target][polyline] != "lanes":
                    continue
                valid = output["vector_mask"][target, polyline]
                vectors = output["map_vectors"][target, polyline][valid]
                if vectors.numel() == 0:
                    continue
                points = torch.cat([vectors[:1, :2], vectors[:, 2:4]], dim=0)
                count = min(points.size(0), self.points_per_lane)
                lanes[target, write_index, :count, :2] = points[:count]
                point_mask[target, write_index, :count] = True
                lane_mask[target, write_index] = True
                write_index += 1
        return {
            "lanes": lanes,
            "lane_point_mask": point_mask,
            "lane_mask": lane_mask,
            "target_headings": output["target_headings"],
            "track_ids": output["track_ids"],
        }
