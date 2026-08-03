#!/usr/bin/env python3
"""Public MATF-GAN model and TrajZoo pipeline integration."""

import copy

import torch

from models.base_model import BaseModel

from .discriminator import MATFDiscriminator
from .generator import MATFGenerator


class MATFGAN(BaseModel):
    """MATF and MATF-GAN in a single paper-aligned model architecture.

    Deterministic MATF training calls ``forward`` with its default zero latent.
    The dedicated MATF adversarial trainer requests Gaussian latents and
    alternates generator/discriminator updates. Both paths operate on complete
    scenes, share a non-rotated spatial grid, and support an independently
    optional global semantic-map branch. Its recurrent state initialization,
    displacement feedback, spatial fusion, and discriminator follow the
    architecture released by the paper's first author.
    """

    scene_joint_evaluation = True

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        interaction_preprocessor,
        interaction_encoder,
        obs_len,
        pred_len,
        input_dim,
        decoder_hidden_dim,
        discriminator_mlp_dim,
        discriminator_dropout,
        noise_dim,
        num_modes,
        inference_noise,
        preprocessor,
        postprocessor,
        map_preprocessor=None,
        map_encoder=None,
    ):
        """Initialize MATF generator, discriminator, and processors.

        Args:
            prediction_head: Point displacement head.
            trajectory_encoder: Registered LSTM history encoder.
            interaction_preprocessor: MATF global-grid preprocessor.
            interaction_encoder: MATF tensor-fusion encoder.
            obs_len: Number of observed positions.
            pred_len: Number of predicted positions.
            input_dim: Coordinate dimension, required to be two.
            decoder_hidden_dim: Autoregressive decoder hidden width.
            discriminator_mlp_dim: Discriminator classifier width.
            discriminator_dropout: Discriminator classifier dropout.
            noise_dim: Scene-global latent width.
            num_modes: Number of sampled joint futures returned by prediction.
            inference_noise: ``zero`` for deterministic MATF or ``gaussian``
                for MATF-GAN prediction.
            preprocessor: Displacement trajectory preprocessor.
            postprocessor: Absolute trajectory postprocessor.
            map_preprocessor: Optional MATF global-raster preprocessor.
            map_encoder: Optional MATF spatial raster encoder.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.interaction_preprocessor = interaction_preprocessor
        self.map_preprocessor = map_preprocessor
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.num_modes = int(num_modes)
        self.inference_noise = str(inference_noise)
        self._validate_parameters(
            prediction_head,
            trajectory_encoder,
            interaction_encoder,
            map_encoder,
        )
        self.generator = MATFGenerator(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            map_encoder=map_encoder,
            fusion_encoder=interaction_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=decoder_hidden_dim,
            noise_dim=noise_dim,
        )
        self.discriminator = MATFDiscriminator(
            trajectory_encoder=copy.deepcopy(trajectory_encoder),
            map_encoder=copy.deepcopy(map_encoder),
            fusion_encoder=copy.deepcopy(interaction_encoder),
            classifier_hidden_dim=discriminator_mlp_dim,
            dropout=discriminator_dropout,
        )

    def _validate_parameters(
        self,
        prediction_head,
        trajectory_encoder,
        interaction_encoder,
        map_encoder,
    ):
        """Validate model components and fixed MATF contracts.

        Args:
            prediction_head: Configured output head.
            trajectory_encoder: Configured LSTM trajectory encoder.
            interaction_encoder: Configured MATF fusion encoder.
            map_encoder: Optional configured MATF map encoder.

        Returns:
            None.
        """
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("MATF-GAN requires trajectory processors.")
        if prediction_head is None or prediction_head.output_dim != 2:
            raise ValueError("MATF-GAN supports only the point head.")
        if trajectory_encoder is None or interaction_encoder is None:
            raise ValueError("MATF-GAN requires trajectory and fusion encoders.")
        if self.interaction_preprocessor is None:
            raise ValueError("MATF-GAN requires MATF spatial preprocessing.")
        if (self.map_preprocessor is None) != (map_encoder is None):
            raise ValueError("MATF map preprocessor and encoder must be paired.")
        if self.obs_len < 2 or self.pred_len <= 0 or self.input_dim != 2:
            raise ValueError("MATF-GAN requires obs_len>=2, pred_len>0, input_dim=2.")
        if trajectory_encoder.input_dim != self.input_dim:
            raise ValueError("trajectory_encoder.input_dim must match input_dim.")
        if self.num_modes <= 0:
            raise ValueError("num_modes must be positive.")

    @property
    def trajectory_encoder(self):
        """Return the generator-owned registered trajectory encoder."""
        return self.generator.trajectory_encoder

    def initialize_discriminator_from_generator(self):
        """Copy deterministic MATF encoders into the discriminator.

        Args:
            None.

        Returns:
            None.
        """
        self.discriminator.trajectory_encoder.load_state_dict(
            self.generator.trajectory_encoder.state_dict()
        )
        self.discriminator.fusion_encoder.load_state_dict(
            self.generator.fusion_encoder.state_dict()
        )
        if self.generator.map_encoder is not None:
            self.discriminator.map_encoder.load_state_dict(
                self.generator.map_encoder.state_dict()
            )

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect scene object lists and source alignment.

        Args:
            batch: Scene-layout loader batch.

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
        """Build padded displacement tensors for selected scene agents.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            max_agents: Padded scene-agent dimension.

        Returns:
            Dictionary of trajectory tensors and masks.
        """
        batch_size = len(scenes)
        tensors = {
            "obs_disp": torch.zeros(batch_size, max_agents, self.obs_len, 2),
            "obs_mask": torch.zeros(
                batch_size, max_agents, self.obs_len, dtype=torch.bool
            ),
            "last_position": torch.zeros(batch_size, max_agents, 2),
            "future_traj": torch.zeros(batch_size, max_agents, self.pred_len, 2),
            "future_disp": torch.zeros(batch_size, max_agents, self.pred_len, 2),
            "future_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
            "agent_mask": torch.zeros(batch_size, max_agents, dtype=torch.bool),
            "target_agent": torch.zeros(batch_size, max_agents, dtype=torch.bool),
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
                tensors["obs_disp"][scene_index, agent_index, 1:] = processed[
                    "obs_disp"
                ]
                for key in ("obs_mask", "last_position"):
                    tensors[key][scene_index, agent_index] = processed[key]
                if "future_disp" in processed:
                    for key in ("future_traj", "future_disp", "future_mask"):
                        tensors[key][scene_index, agent_index] = processed[key]
                tensors["agent_mask"][scene_index, agent_index] = True
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
        return tensors

    def _prepare_spatial_features(self, tensors):
        """Build and batch shared scene spatial frames.

        Args:
            tensors: Padded agent tensors containing positions and masks.

        Returns:
            Tuple of batched network features and per-scene spatial frames.
        """
        frames = [
            self.interaction_preprocessor(
                tensors["last_position"][scene_index],
                tensors["agent_mask"][scene_index],
            )
            for scene_index in range(tensors["agent_mask"].size(0))
        ]
        return {
            "cell_index": torch.stack([frame["cell_index"] for frame in frames]),
            "cell_mask": torch.stack([frame["cell_mask"] for frame in frames]),
        }, frames

    def _prepare_map_features(self, samples, frames):
        """Rasterize optional maps in their corresponding MATF frames.

        Args:
            samples: Raw sample dictionaries.
            frames: Per-scene MATF spatial frames.

        Returns:
            Batched raster dictionary or ``None``.
        """
        if self.map_preprocessor is None:
            return None
        features = []
        for scene_index, frame in enumerate(frames):
            sample = samples[scene_index] if scene_index < len(samples) else {}
            features.append(
                self.map_preprocessor.process_sample(
                    sample if isinstance(sample, dict) else {}, frame
                )
            )
        return {
            "raster": torch.stack([item["raster"] for item in features]),
            "map_mask": torch.stack([item["map_mask"] for item in features]),
        }

    @staticmethod
    def _build_metadata(batch, raw, scenes, selected):
        """Create scene-to-object prediction alignment metadata.

        Args:
            batch: Original loader batch.
            raw: Original object lists.
            scenes: Selected object lists.
            selected: Selected source indices.

        Returns:
            Metadata dictionary.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [[obj.get("track_id") for obj in scene] for scene in scenes],
            "class_names": [
                [obj.get("agent_class", obj.get("class", "unknown")) for obj in scene]
                for scene in scenes
            ],
            "selected_indices": selected,
            "num_agents": [len(scene) for scene in scenes],
            "num_objects": [len(scene) for scene in raw],
        }

    def preprocess(self, batch):
        """Convert one scene-layout batch into MATF tensors.

        Args:
            batch: Scene-layout loader dictionary.

        Returns:
            Batch copy containing model input, training output, and metadata.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError("MATF-GAN expects a scene-layout dictionary.")
        raw, scenes, selected = self._collect_scene_objects(batch)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        tensors = self._collect_agent_tensors(scenes, max_agents)
        spatial, frames = self._prepare_spatial_features(tensors)
        model_input = {
            "obs_disp": tensors["obs_disp"],
            "obs_mask": tensors["obs_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "spatial_features": spatial,
            "pred_len": self.pred_len,
        }
        map_features = self._prepare_map_features(batch.get("samples", []), frames)
        if map_features is not None:
            model_input["map_features"] = map_features
        training_mask = (
            tensors["future_mask"]
            & tensors["agent_mask"].unsqueeze(-1)
            & tensors["target_agent"].unsqueeze(-1)
            & spatial["cell_mask"].unsqueeze(-1)
        )
        result = dict(batch)
        result["input"] = model_input
        result["output"] = {
            "target": tensors["future_traj"],
            "target_disp": tensors["future_disp"],
            "mask": training_mask,
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "target_agent": tensors["target_agent"],
        }
        result["metadata"] = self._build_metadata(batch, raw, scenes, selected)
        return result

    def forward(
        self,
        inputs,
        num_samples=None,
        sample_noise=False,
        user_noise=None,
    ):
        """Generate one or more joint displacement futures.

        Args:
            inputs: Preprocessed MATF inputs.
            num_samples: Number of joint scene futures. ``None`` returns one
                trajectory without a mode axis for supervised training.
            sample_noise: Whether unspecified latents are Gaussian or zero.
            user_noise: Optional tensor or sequence of explicit latents.

        Returns:
            Displacements shaped ``[B,N,K,T,2]``.
        """
        return_single = num_samples is None
        num_samples = 1 if return_single else int(num_samples)
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if user_noise is None:
            noises = [None] * num_samples
        elif num_samples == 1 and torch.is_tensor(user_noise):
            noises = [user_noise]
        else:
            noises = list(user_noise)
            if len(noises) != num_samples:
                raise ValueError("user_noise must provide one tensor per sample.")
        predictions = torch.stack(
            [
                self.generator(
                    inputs,
                    sample_noise=sample_noise,
                    user_noise=noise,
                )
                for noise in noises
            ],
            dim=2,
        )
        return predictions[:, :, 0] if return_single else predictions

    def discriminate(self, inputs, future_displacements, future_mask):
        """Score observed-plus-future trajectories with contextual MATF-D.

        Args:
            inputs: Preprocessed MATF inputs.
            future_displacements: Candidate future ``[B,N,T,2]``.
            future_mask: Valid future steps ``[B,N,T]``.

        Returns:
            Per-agent real/fake logits ``[B,N]``.
        """
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        observed_mask = torch.cat(
            [
                obs_mask[..., :1],
                obs_mask[..., 1:] & obs_mask[..., :-1],
            ],
            dim=-1,
        )
        complete = torch.cat([inputs["obs_disp"], future_displacements], dim=2)
        complete_mask = torch.cat([observed_mask, future_mask], dim=2)
        return self.discriminator(inputs, complete, complete_mask)

    @classmethod
    def _duplicate_scene_batch(cls, value, batch_size):
        """Duplicate every batch-aligned tensor for joint real/fake scoring.

        Args:
            value: Nested model-input value.
            batch_size: Number of original scenes.

        Returns:
            Matching structure with batch-aligned tensors concatenated twice.
        """
        if torch.is_tensor(value):
            if value.dim() > 0 and value.size(0) == batch_size:
                return torch.cat([value, value], dim=0)
            return value
        if isinstance(value, dict):
            return {
                key: cls._duplicate_scene_batch(item, batch_size)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._duplicate_scene_batch(item, batch_size) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._duplicate_scene_batch(item, batch_size) for item in value)
        return value

    def discriminate_real_fake(
        self,
        inputs,
        real_future_displacements,
        fake_future_displacements,
        future_mask,
    ):
        """Classify real and fake trajectories in one BatchNorm population.

        Args:
            inputs: Preprocessed MATF scene inputs.
            real_future_displacements: Ground-truth futures ``[B,N,T,2]``.
            fake_future_displacements: Generated futures ``[B,N,T,2]``.
            future_mask: Valid future-step mask ``[B,N,T]``.

        Returns:
            Pair of real and fake per-agent logits, each shaped ``[B,N]``.
        """
        batch_size = real_future_displacements.size(0)
        if fake_future_displacements.shape != real_future_displacements.shape:
            raise ValueError("Real and fake MATF futures must have equal shapes.")
        if future_mask.shape != real_future_displacements.shape[:-1]:
            raise ValueError("MATF future_mask must match future trajectories.")
        combined_inputs = self._duplicate_scene_batch(inputs, batch_size)
        combined_future = torch.cat(
            [
                real_future_displacements,
                fake_future_displacements,
            ],
            dim=0,
        )
        combined_mask = torch.cat([future_mask, future_mask], dim=0)
        combined_scores = self.discriminate(
            combined_inputs,
            combined_future,
            combined_mask,
        )
        return combined_scores[:batch_size], combined_scores[batch_size:]

    def postprocess(self, raw_output, model_input):
        """Integrate predicted displacements into world trajectories.

        Args:
            raw_output: Displacements ``[B,N,K,T,2]``.
            model_input: Inputs containing last observed positions.

        Returns:
            Absolute trajectories ``[B,N,K,T,2]``.
        """
        return self.postprocessor.process(raw_output, model_input["last_position"])

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move model inputs to one device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Matching device-local structure.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device) for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._move_to_device(item, device) for item in value)
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict joint multimodal futures for one raw scene.

        Args:
            sample: Scene dictionary containing ``objects`` and optional
                unified ``map_data``.

        Returns:
            Public trajectory dictionary for selected scene agents.
        """
        if not isinstance(sample, dict):
            raise TypeError("MATF-GAN prediction expects one scene dictionary.")
        objects = [
            obj
            for obj in sample.get("objects", [])
            if bool(obj.get("use_as_past", True))
            and (
                bool(obj.get("target_agent", True))
                or bool(obj.get("use_as_context", False))
            )
        ]
        if not objects:
            raise ValueError("MATF-GAN prediction received no usable agents.")
        batch = self.preprocess(
            {
                "layout": "scene",
                "objects": [objects],
                "samples": [sample],
                "selected_indices": [list(range(len(objects)))],
            }
        )
        device = next(self.parameters()).device
        inputs = self._move_to_device(batch["input"], device)
        was_training = self.training
        self.eval()
        raw = self.forward(
            inputs,
            num_samples=self.num_modes,
            sample_noise=self.inference_noise == "gaussian",
        )
        trajectories = self.postprocess(raw, inputs)[:, : len(objects)]
        self.train(was_training)
        probabilities = torch.full(
            trajectories.shape[:3],
            1.0 / self.num_modes,
            dtype=trajectories.dtype,
            device=trajectories.device,
        )
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": None,
        }
