#!/usr/bin/env python3
"""DESIRE: stochastic sampling with IOC-style ranking and refinement."""

import torch

from models.base_model import BaseModel

from .ranking_refinement import DESIRERankingRefinement
from .sample_generator import DESIRESampleGenerator


class DESIRE(BaseModel):
    """Paper-aligned DESIRE scene-level trajectory predictor.

    Decoder1 independently generates multiple relative-position candidates for
    every agent from a CVAE posterior during training or a standard-normal
    prior during inference. Decoder2 then scores and refines those candidates
    using accumulated rewards, optional static raster context, and optional
    log-polar interaction pooling across other agents' samples.

    Training applies one ranking/refinement pass and returns every tensor needed
    by ``DESIRELoss``. Public prediction applies gradient-free iterative
    feedback, ranks candidates by learned probability, and returns the highest
    scoring configured modes in absolute world coordinates.
    """

    minimum_observations = 2

    def __init__(
        self,
        prediction_head,
        preprocessor,
        postprocessor,
        obs_len,
        pred_len,
        input_dim,
        temporal_convolution_dim,
        temporal_kernel_size,
        hidden_dim,
        latent_hidden_dim,
        latent_dim,
        decoder_input_dim,
        velocity_embedding_dim,
        radial_boundaries,
        angular_bins,
        interaction_chunk_size,
        use_interaction,
        num_samples,
        num_modes,
        refinement_iterations,
        min_latent_log_variance,
        max_latent_log_variance,
        gradient_clip_norm,
        map_preprocessor=None,
        map_encoder=None,
    ):
        """Initialize DESIRE sample generation and ranking/refinement modules.

        Args:
            prediction_head: Point projection used by Decoder1.
            preprocessor: Relative-position trajectory preprocessor.
            postprocessor: Translation back to absolute world coordinates.
            obs_len: Number of observed positions.
            pred_len: Number of future positions.
            input_dim: Coordinate dimension, required to be two.
            temporal_convolution_dim: Encoder temporal feature width.
            temporal_kernel_size: Adjacent points per temporal window.
            hidden_dim: Encoder and Decoder2 hidden width.
            latent_hidden_dim: Posterior hidden-layer width.
            latent_dim: Gaussian latent width.
            decoder_input_dim: Decoder1 feedback-embedding width.
            velocity_embedding_dim: SCF velocity branch width.
            radial_boundaries: Log-polar interaction ring boundaries.
            angular_bins: Log-polar angular sectors.
            interaction_chunk_size: Target candidates pooled together.
            use_interaction: Whether to enable DESIRE-SI interaction context.
            num_samples: Number of CVAE candidates generated per agent.
            num_modes: Highest-scoring modes returned by prediction.
            refinement_iterations: Gradient-free inference correction cycles.
            min_latent_log_variance: Posterior log-variance lower clamp.
            max_latent_log_variance: Posterior log-variance upper clamp.
            gradient_clip_norm: Global L2 gradient clipping threshold.
            map_preprocessor: Optional global static raster builder.
            map_encoder: Optional global static raster CNN.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_samples = int(num_samples)
        self.num_modes = int(num_modes)
        self.refinement_iterations = int(refinement_iterations)
        self.use_interaction = bool(use_interaction)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self._validate_parameters(prediction_head)
        self.sample_generator = DESIRESampleGenerator(
            prediction_head=prediction_head,
            input_dim=self.input_dim,
            temporal_convolution_dim=temporal_convolution_dim,
            temporal_kernel_size=temporal_kernel_size,
            hidden_dim=self.hidden_dim,
            latent_hidden_dim=latent_hidden_dim,
            latent_dim=latent_dim,
            decoder_input_dim=decoder_input_dim,
            pred_len=self.pred_len,
            min_latent_log_variance=min_latent_log_variance,
            max_latent_log_variance=max_latent_log_variance,
        )
        map_dim = (
            0 if self.map_encoder is None else int(self.map_encoder.embedding_dim)
        )
        self.ranking_refinement = DESIRERankingRefinement(
            hidden_dim=self.hidden_dim,
            velocity_embedding_dim=velocity_embedding_dim,
            map_dim=map_dim,
            use_interaction=self.use_interaction,
            radial_boundaries=radial_boundaries,
            angular_bins=angular_bins,
            interaction_chunk_size=interaction_chunk_size,
            pred_len=self.pred_len,
            input_dim=self.input_dim,
        )

    def _validate_parameters(self, prediction_head):
        """Validate DESIRE's fixed paper and repository contracts.

        Args:
            prediction_head: Configured trajectory output head.

        Returns:
            None.
        """
        if prediction_head is None or prediction_head.output_dim != 2:
            raise ValueError("DESIRE supports only the point head.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("DESIRE requires trajectory processors.")
        if (self.map_preprocessor is None) != (self.map_encoder is None):
            raise ValueError(
                "DESIRE map preprocessor and encoder must be paired."
            )
        if self.map_preprocessor is not None and (
            int(self.map_preprocessor.num_channels)
            != int(self.map_encoder.map_channels)
        ):
            raise ValueError(
                "DESIRE raster channel count must match its map encoder."
            )
        if self.obs_len < 2 or self.pred_len <= 0 or self.input_dim != 2:
            raise ValueError(
                "DESIRE requires obs_len>=2, pred_len>0, and input_dim=2."
            )
        if self.hidden_dim <= 0 or self.num_samples <= 0:
            raise ValueError("DESIRE dimensions and num_samples must be positive.")
        if not 1 <= self.num_modes <= self.num_samples:
            raise ValueError("DESIRE num_modes must be within num_samples.")
        if self.refinement_iterations < 0:
            raise ValueError("DESIRE refinement_iterations must be non-negative.")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("DESIRE gradient_clip_norm must be positive.")

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect loader-selected scenes and source alignment.

        Args:
            batch: Raw scene-layout loader batch.

        Returns:
            Tuple of raw scenes, selected scenes, and selected source indices.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw = [
            sample.get("objects", []) if isinstance(sample, dict) else []
            for sample in samples
        ]
        if len(raw) != len(scenes):
            raw = scenes
        selected = batch.get("selected_indices")
        if selected is None:
            selected = [list(range(len(scene))) for scene in scenes]
        return raw, scenes, selected

    def _collect_agent_tensors(self, scenes, max_agents):
        """Preprocess and pad selected scene agents without dropping slots.

        Args:
            scenes: Object dictionaries grouped by scene.
            max_agents: Shared padded agent dimension.

        Returns:
            Relative trajectories, world anchors, and validity masks.
        """
        batch_size = len(scenes)
        tensors = {
            "obs_traj": torch.zeros(
                batch_size, max_agents, self.obs_len, self.input_dim
            ),
            "obs_mask": torch.zeros(
                batch_size, max_agents, self.obs_len, dtype=torch.bool
            ),
            "last_position": torch.zeros(
                batch_size, max_agents, self.input_dim
            ),
            "future_traj": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "future_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
            "agent_mask": torch.zeros(
                batch_size, max_agents, dtype=torch.bool
            ),
            "target_agent": torch.zeros(
                batch_size, max_agents, dtype=torch.bool
            ),
        }
        for scene_index, objects in enumerate(scenes):
            for agent_index, obj in enumerate(objects):
                processed = self.preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue
                for key in ("obs_traj", "obs_mask", "last_position"):
                    tensors[key][scene_index, agent_index] = processed[key]
                if "future_traj" in processed:
                    tensors["future_traj"][scene_index, agent_index] = processed[
                        "future_traj"
                    ]
                    tensors["future_mask"][scene_index, agent_index] = processed[
                        "future_mask"
                    ]
                tensors["agent_mask"][scene_index, agent_index] = True
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
        return tensors

    def _prepare_map_features(self, samples, tensors):
        """Rasterize optional static context once for every scene.

        Args:
            samples: Raw scene dictionaries.
            tensors: Agent tensors containing anchors and masks.

        Returns:
            Batched raster and world-frame tensors, or ``None``.
        """
        if self.map_preprocessor is None:
            return None
        features = []
        for scene_index in range(tensors["agent_mask"].size(0)):
            valid = tensors["agent_mask"][scene_index]
            center = (
                tensors["last_position"][scene_index, valid].mean(dim=0)
                if valid.any()
                else tensors["last_position"].new_zeros(self.input_dim)
            )
            sample = samples[scene_index] if scene_index < len(samples) else {}
            features.append(self.map_preprocessor.process_sample(
                sample if isinstance(sample, dict) else {}, center
            ))
        return {
            key: torch.stack([feature[key] for feature in features])
            for key in ("raster", "map_mask", "origin", "resolution")
        }

    @staticmethod
    def _build_metadata(batch, raw, scenes, selected):
        """Build prediction alignment metadata.

        Args:
            batch: Original loader batch.
            raw: Original object lists.
            scenes: Loader-selected object lists.
            selected: Selected source indices.

        Returns:
            Scene, track, class, and source-alignment metadata.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [
                [obj.get("track_id") for obj in scene] for scene in scenes
            ],
            "class_names": [
                [
                    obj.get("agent_class", obj.get("class", "unknown"))
                    for obj in scene
                ]
                for scene in scenes
            ],
            "selected_indices": selected,
            "num_agents": [len(scene) for scene in scenes],
            "num_objects": [len(scene) for scene in raw],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into DESIRE model and loss tensors.

        Args:
            batch: Raw scene-layout loader dictionary.

        Returns:
            Batch copy containing ``input``, ``output``, and ``metadata``.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError("DESIRE expects a scene-layout dictionary.")
        raw, scenes, selected = self._collect_scene_objects(batch)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        tensors = self._collect_agent_tensors(scenes, max_agents)
        model_input = {
            "obs_traj": tensors["obs_traj"],
            "obs_mask": tensors["obs_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "future_traj": tensors["future_traj"],
            "future_mask": tensors["future_mask"],
        }
        map_features = self._prepare_map_features(
            batch.get("samples", []), tensors
        )
        if map_features is not None:
            model_input["map_features"] = map_features
        training_mask = (
            tensors["future_mask"]
            & tensors["agent_mask"].unsqueeze(-1)
            & tensors["target_agent"].unsqueeze(-1)
        )
        result = dict(batch)
        result["input"] = model_input
        result["output"] = {
            "target": tensors["future_traj"],
            "mask": training_mask,
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "target_agent": tensors["target_agent"],
        }
        result["metadata"] = self._build_metadata(
            batch, raw, scenes, selected
        )
        return result

    def _encode_map(self, inputs):
        """Encode the optional static raster once for the complete scene.

        Args:
            inputs: Model inputs containing optional map features.

        Returns:
            Pair ``(encoded_map, map_frame)`` or ``(None, None)``.
        """
        if self.map_encoder is None:
            return None, None
        map_features = inputs.get("map_features")
        if not isinstance(map_features, dict):
            raise ValueError("Configured DESIRE map features are missing.")
        encoded = self.map_encoder(
            map_features["raster"], map_features["map_mask"]
        )
        frame = {
            key: map_features[key]
            for key in ("origin", "resolution", "map_mask")
        }
        return encoded, frame

    def forward(self, inputs, use_posterior=None, num_samples=None):
        """Generate, rank, and refine one set of DESIRE candidates.

        Args:
            inputs: Preprocessed scene tensors.
            use_posterior: Whether to use future-conditioned posterior samples;
                ``None`` enables them when future tensors are present.
            num_samples: Optional candidate-count override.

        Returns:
            Dictionary containing initial samples, learned scores, one-pass
            refinements, past encodings, and latent distributions.
        """
        if use_posterior is None:
            use_posterior = (
                "future_traj" in inputs and "future_mask" in inputs
            )
        count = self.num_samples if num_samples is None else int(num_samples)
        generated = self.sample_generator(
            obs_traj=inputs["obs_traj"],
            obs_mask=inputs["obs_mask"],
            agent_mask=inputs["agent_mask"],
            num_samples=count,
            future_traj=inputs.get("future_traj"),
            future_mask=inputs.get("future_mask"),
            use_posterior=bool(use_posterior),
        )
        encoded_map, map_frame = self._encode_map(inputs)
        ranked = self.ranking_refinement(
            candidates=generated["samples"],
            past_encoding=generated["past_encoding"],
            last_position=inputs["last_position"],
            agent_mask=inputs["agent_mask"],
            map_features=encoded_map,
            map_frame=map_frame,
        )
        return {
            **generated,
            **ranked,
            "refined_samples": (
                generated["samples"] + ranked["refinements"]
            ),
        }

    def _iterative_refinement(self, inputs, generated, encoded_map, map_frame):
        """Apply inference-only feedback through the same ranking module.

        Args:
            inputs: Preprocessed inference tensors.
            generated: Prior sample-generator output.
            encoded_map: Optional static scene features.
            map_frame: Optional world-to-raster frame.

        Returns:
            Final candidate positions and their final learned scores.
        """
        candidates = generated["samples"]
        ranked = self.ranking_refinement(
            candidates=candidates,
            past_encoding=generated["past_encoding"],
            last_position=inputs["last_position"],
            agent_mask=inputs["agent_mask"],
            map_features=encoded_map,
            map_frame=map_frame,
        )
        for _ in range(self.refinement_iterations):
            candidates = candidates + ranked["refinements"]
            ranked = self.ranking_refinement(
                candidates=candidates,
                past_encoding=generated["past_encoding"],
                last_position=inputs["last_position"],
                agent_mask=inputs["agent_mask"],
                map_features=encoded_map,
                map_frame=map_frame,
            )
        return candidates, ranked["scores"]

    def postprocess(self, raw_output, model_input):
        """Translate relative DESIRE trajectories to world coordinates.

        Args:
            raw_output: Relative positions shaped ``[B,N,K,T,2]``.
            model_input: Inputs containing world ``last_position`` anchors.

        Returns:
            Absolute world trajectories with matching leading dimensions.
        """
        return self.postprocessor.process(
            raw_output, model_input["last_position"]
        )

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move inference tensors to one device.

        Args:
            value: Tensor or nested tensor container.
            device: Destination device.

        Returns:
            Matching device-local structure.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._move_to_device(item, device) for item in value)
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict ranked and iteratively refined futures for one raw scene.

        Args:
            sample: Scene dictionary containing selected objects and optional
                unified static ``map_data``.

        Returns:
            Public trajectory dictionary containing absolute trajectories,
            normalized learned probabilities, and no covariance.
        """
        if not isinstance(sample, dict):
            raise TypeError("DESIRE prediction expects one scene dictionary.")
        objects = [
            dict(obj, future_traj=None)
            for obj in sample.get("objects", [])
            if bool(obj.get("use_as_past", True))
            and (
                bool(obj.get("target_agent", True))
                or bool(obj.get("use_as_context", False))
            )
        ]
        if not objects:
            raise ValueError("DESIRE prediction received no usable agents.")
        inference_sample = dict(sample)
        inference_sample["objects"] = objects
        batch = self.preprocess({
            "layout": "scene",
            "objects": [objects],
            "samples": [inference_sample],
            "selected_indices": [list(range(len(objects)))],
        })
        device = next(self.parameters()).device
        inputs = self._move_to_device(batch["input"], device)
        inputs.pop("future_traj", None)
        inputs.pop("future_mask", None)
        was_training = self.training
        self.eval()
        generated = self.sample_generator(
            obs_traj=inputs["obs_traj"],
            obs_mask=inputs["obs_mask"],
            agent_mask=inputs["agent_mask"],
            num_samples=self.num_samples,
            use_posterior=False,
        )
        encoded_map, map_frame = self._encode_map(inputs)
        candidates, scores = self._iterative_refinement(
            inputs, generated, encoded_map, map_frame
        )
        probabilities = torch.softmax(scores, dim=-1)
        selected_probability, selected_index = probabilities.topk(
            self.num_modes, dim=-1
        )
        selected_index = selected_index.unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, -1, self.pred_len, self.input_dim
        )
        selected = candidates.gather(2, selected_index)
        selected_probability = selected_probability / selected_probability.sum(
            dim=-1, keepdim=True
        ).clamp_min(torch.finfo(selected_probability.dtype).eps)
        trajectories = self.postprocess(selected, inputs)[:, : len(objects)]
        probabilities = selected_probability[:, : len(objects)]
        self.train(was_training)
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": None,
        }
