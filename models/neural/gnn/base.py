#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared scene/runtime pipeline for direct graph trajectory predictors."""

from abc import abstractmethod

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import MLPDecoder


class BaseGNN(BaseModel):
    """Shared scene pipeline for direct agent-interaction GNN predictors.

    A registered trajectory encoder converts each valid agent's observed
    displacement history into a node embedding. A registered sparse graph
    encoder then exchanges information over topology produced independently
    for each scene. The resulting contextual node representation is decoded
    directly into one or more future displacement trajectories.

    Concrete models own and validate their graph architecture while this base
    class owns the common scene preparation, trajectory decoding, and public
    prediction contract.

    Args:
        prediction_head: Projection from decoder features to trajectory values.
        trajectory_encoder: Mask-aware LSTM or MLP history encoder.
        interaction_preprocessor: Per-scene sparse topology constructor.
        interaction_encoder: GCN or GAT node-message-passing encoder.
        obs_len: Number of observed positions.
        pred_len: Number of future positions.
        input_dim: Number of trajectory features per timestep.
        hidden_dim: Contextual node and decoder feature dimension.
        num_modes: Number of direct trajectory hypotheses.
        decoder_hidden_dim: Width of hidden decoder MLP layers.
        decoder_num_layers: Number of decoder linear layers.
        decoder_dropout: Dropout after hidden decoder activations.
        preprocessor: Per-agent displacement preprocessor.
        postprocessor: Displacement-to-absolute trajectory postprocessor.

    Input:
        Scene-layout batches containing selected object dictionaries.

    Returns:
        A tensor ``[B,N,T,C]`` for one mode, or a dictionary containing
        ``pred_trajs [B,N,K,T,2]`` and confidence values for multiple modes.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        interaction_preprocessor,
        interaction_encoder,
        obs_len,
        pred_len,
        input_dim,
        hidden_dim,
        num_modes,
        decoder_hidden_dim,
        decoder_num_layers,
        decoder_dropout,
        preprocessor,
        postprocessor,
    ):
        """Initialize trajectory, graph, decoder, and output components.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Encodes masked observed displacements.
            interaction_preprocessor: Constructs one graph per scene.
            interaction_encoder: Contextualizes trajectory node embeddings.
            obs_len: Number of observed positions.
            pred_len: Number of future positions.
            input_dim: Per-timestep trajectory feature dimension.
            hidden_dim: Graph output and decoder feature dimension.
            num_modes: Number of output trajectory modes.
            decoder_hidden_dim: Hidden decoder MLP width.
            decoder_num_layers: Total decoder linear layers.
            decoder_dropout: Hidden decoder dropout probability.
            preprocessor: Per-agent trajectory preprocessor.
            postprocessor: Converts displacements to absolute positions.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_modes = int(num_modes)
        self.decoder_hidden_dim = (
            None
            if decoder_hidden_dim is None
            else int(decoder_hidden_dim)
        )
        self.decoder_num_layers = int(decoder_num_layers)
        self.decoder_dropout = float(decoder_dropout)
        self._validate_parameters()
        self.decoder = MLPDecoder(
            input_dim=self.hidden_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=self.num_modes,
            hidden_dim=self.decoder_hidden_dim,
            num_layers=self.decoder_num_layers,
            dropout=self.decoder_dropout,
        )
        self.confidence_head = (
            nn.Linear(self.hidden_dim, self.num_modes)
            if self.num_modes > 1
            else None
        )

    def _validate_parameters(self):
        """Validate model dimensions and composed component contracts.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError(f"{type(self).__name__} requires a prediction_head.")
        if self.trajectory_encoder is None:
            raise ValueError(f"{type(self).__name__} requires a trajectory_encoder.")
        if self.interaction_preprocessor is None:
            raise ValueError(
                f"{type(self).__name__} requires an interaction_preprocessor."
            )
        if self.interaction_encoder is None:
            raise ValueError(
                f"{type(self).__name__} requires an interaction_encoder."
            )
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError(
                f"{type(self).__name__} requires trajectory pre- and "
                "postprocessors."
            )
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least two.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if self.num_modes <= 0:
            raise ValueError("num_modes must be positive.")
        if self.decoder_hidden_dim is not None and self.decoder_hidden_dim <= 0:
            raise ValueError("decoder_hidden_dim must be positive when set.")
        if self.decoder_num_layers <= 0:
            raise ValueError("decoder_num_layers must be positive.")
        if not 0.0 <= self.decoder_dropout < 1.0:
            raise ValueError("decoder_dropout must be in [0,1).")
        if int(self.trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError(
                "trajectory_encoder.input_dim must match model input_dim."
            )
        encoder_obs_len = getattr(self.trajectory_encoder, "obs_len", None)
        expected_encoder_obs_len = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len) != expected_encoder_obs_len
        ):
            raise ValueError(
                "trajectory_encoder.obs_len does not match the selected "
                "trajectory representation."
            )
        if int(self.interaction_encoder.input_dim) != int(
            self.trajectory_encoder.embedding_dim
        ):
            raise ValueError(
                "interaction_encoder.input_dim must match "
                "trajectory_encoder.embedding_dim."
            )
        if int(self.interaction_encoder.embedding_dim) != self.hidden_dim:
            raise ValueError(
                "interaction_encoder.embedding_dim must match model hidden_dim."
            )
        if getattr(self.prediction_head, "trajectory_level", False):
            raise ValueError("GNN models do not support trajectory-level heads.")
        if (
            getattr(self.prediction_head, "requires_single_mode", False)
            and self.num_modes != 1
        ):
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes > 1 and int(self.prediction_head.output_dim) != 2:
            raise ValueError("Multimodal GNN output requires the point head.")
        if not callable(getattr(self.prediction_head, "position", None)):
            raise TypeError("GNN prediction_head must expose position().")
        if not callable(getattr(self.prediction_head, "covariance", None)):
            raise TypeError("GNN prediction_head must expose covariance().")
        self._validate_graph_architecture()

    @abstractmethod
    def _validate_graph_architecture(self):
        """Validate the concrete model's required graph encoder."""
        raise NotImplementedError

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect selected scene objects and their source indices.

        Args:
            batch: Scene-layout loader batch.

        Returns:
            Tuple ``(raw_scenes, selected_scenes, selected_indices)``.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw_scenes = [
            sample.get("objects", []) if isinstance(sample, dict) else []
            for sample in samples
        ]
        if len(raw_scenes) != len(scenes):
            raw_scenes = scenes
        selected_indices = batch.get("selected_indices")
        if selected_indices is None:
            selected_indices = [
                list(range(len(objects))) for objects in scenes
            ]
        return raw_scenes, scenes, selected_indices

    def _collect_agent_tensors(self, scenes, batch_size, max_agents):
        """Preprocess selected agents into padded scene tensors.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            batch_size: Number of scenes.
            max_agents: Shared padded agent dimension.

        Returns:
            Tuple containing trajectory tensors, valid-agent mask, and
            target-agent mask.
        """
        observation_length = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        tensors = {
            "observation": torch.zeros(
                batch_size,
                max_agents,
                observation_length,
                self.input_dim,
            ),
            "observation_mask": torch.zeros(
                batch_size,
                max_agents,
                observation_length,
                dtype=torch.bool,
            ),
            "last_position": torch.zeros(
                batch_size, max_agents, self.input_dim
            ),
            "target": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "target_mask": torch.zeros(
                batch_size,
                max_agents,
                self.pred_len,
                dtype=torch.bool,
            ),
        }
        agent_mask = torch.zeros(
            batch_size,
            max_agents,
            dtype=torch.bool,
        )
        target_agent = torch.zeros_like(agent_mask)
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
                observation = processed[self.preprocessor.observation_field]
                observation_mask = processed["obs_mask"]
                if observation.size(0) != observation_mask.size(0):
                    observation_mask = (
                        observation_mask[1:] & observation_mask[:-1]
                    )
                tensors["observation"][scene_index, agent_index] = observation
                tensors["observation_mask"][
                    scene_index, agent_index
                ] = observation_mask
                tensors["last_position"][scene_index, agent_index] = processed[
                    "last_position"
                ]
                target_field = self.preprocessor.target_field
                if target_field in processed:
                    tensors["target"][scene_index, agent_index] = processed[
                        target_field
                    ]
                    tensors["target_mask"][
                        scene_index, agent_index
                    ] = processed["future_mask"]
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(
                    obj["target_agent"]
                )
        return tensors, agent_mask, target_agent

    def _prepare_graphs(self, last_position, agent_mask, num_agents):
        """Construct sparse topology independently for every scene.

        Args:
            last_position: Current positions shaped ``[B,N,input_dim]``.
            agent_mask: Valid-agent mask shaped ``[B,N]``.
            num_agents: Unpadded selected-agent counts.

        Returns:
            Dictionary containing the list of per-scene graph dictionaries.
        """
        graphs = []
        for scene_index, count in enumerate(num_agents):
            graph = self.interaction_preprocessor(
                positions=last_position[scene_index, :count],
                agent_mask=agent_mask[scene_index, :count],
            )
            graphs.append(graph)
        return {"graphs": graphs}

    @staticmethod
    def _build_metadata(
        batch,
        raw_scenes,
        scenes,
        selected_indices,
        num_agents,
    ):
        """Build scene-to-object prediction alignment metadata.

        Args:
            batch: Original loader batch.
            raw_scenes: Original object lists.
            scenes: Selected object lists.
            selected_indices: Selected indices in each original scene.
            num_agents: Selected-agent counts.

        Returns:
            Metadata dictionary preserving identifiers and alignment.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [
                [obj.get("track_id") for obj in objects]
                for objects in scenes
            ],
            "class_names": [
                [
                    obj.get("agent_class", obj.get("class", "unknown"))
                    for obj in objects
                ]
                for objects in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": [len(objects) for objects in raw_scenes],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into GNN inputs and targets.

        Args:
            batch: Scene-layout loader dictionary.

        Returns:
            Copy of ``batch`` containing ``input``, ``output``, and
            ``metadata`` dictionaries.
        """
        if not isinstance(batch, dict):
            raise TypeError(f"{type(self).__name__}.preprocess expects a dict.")
        if batch.get("layout") != "scene":
            raise ValueError(f"{type(self).__name__} expects scene layout.")
        raw_scenes, scenes, selected_indices = self._collect_scene_objects(
            batch
        )
        batch_size = len(scenes)
        max_agents = max(
            max((len(objects) for objects in scenes), default=0),
            1,
        )
        tensors, agent_mask, target_agent = self._collect_agent_tensors(
            scenes,
            batch_size,
            max_agents,
        )
        num_agents = [len(objects) for objects in scenes]
        graph_features = self._prepare_graphs(
            tensors["last_position"],
            agent_mask,
            num_agents,
        )
        training_mask = (
            tensors["target_mask"]
            & agent_mask.unsqueeze(-1)
            & target_agent.unsqueeze(-1)
        )
        model_batch = dict(batch)
        model_batch["input"] = {
            "observation": tensors["observation"],
            "observation_mask": tensors["observation_mask"],
            "agent_mask": agent_mask,
            "target_agent": target_agent,
            "last_position": tensors["last_position"],
            "graph_features": graph_features,
            "pred_len": self.pred_len,
        }
        model_batch["output"] = {
            "target": tensors["target"],
            "mask": training_mask,
            "last_position": tensors["last_position"],
            "target_agent": target_agent,
            "agent_mask": agent_mask,
        }
        model_batch["metadata"] = self._build_metadata(
            batch,
            raw_scenes,
            scenes,
            selected_indices,
            num_agents,
        )
        return model_batch

    def _encode_trajectories(self, inputs):
        """Encode every valid agent's observed displacement history.

        Args:
            inputs: Model inputs containing displacement histories and graphs.

        Returns:
            Motion node embeddings shaped ``[B,N,embedding_dim]``.
        """
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"]
        return self.trajectory_encoder(observation, observation_mask)

    @abstractmethod
    def _apply_graph_encoder(
        self,
        node_embeddings,
        graph_features,
        agent_mask,
    ):
        """Apply the concrete model's graph architecture to motion nodes."""
        raise NotImplementedError

    def _encode_nodes(self, inputs):
        """Encode histories and exchange graph messages."""
        motion = self._encode_trajectories(inputs)
        return self._apply_graph_encoder(
            motion,
            inputs["graph_features"],
            inputs["agent_mask"],
        )

    def forward(self, inputs):
        """Predict complete future displacement trajectories.

        Args:
            inputs: Preprocessed scene input dictionary.

        Returns:
            Single-mode raw head tensor, or multimodal prediction dictionary.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                f"{type(self).__name__} pred_len must match its configuration."
            )
        context = self._encode_nodes(inputs)
        features = self.decoder(context)
        raw = self.prediction_head(features)
        agent_mask = inputs["agent_mask"].to(
            device=raw.device,
            dtype=raw.dtype,
        )
        raw = raw * agent_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        if self.num_modes == 1:
            return raw.squeeze(-3)
        confidence_logits = self.confidence_head(context)
        confidence_logits = confidence_logits * agent_mask.unsqueeze(-1)
        confidences = torch.softmax(confidence_logits, dim=-1)
        confidences = confidences * agent_mask.unsqueeze(-1)
        return {
            "pred_trajs": raw,
            "conf_logits": confidence_logits,
            "confidences": confidences,
        }

    @classmethod
    def _move_to_device(cls, value, device):
        """Move nested tensors, graph lists, and dictionaries to a device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Value with every contained tensor moved to ``device``.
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

    def postprocess(self, raw_output, model_input):
        """Convert raw head output into absolute trajectory distributions.

        Args:
            raw_output: Single-mode tensor or multimodal prediction dictionary.
            model_input: Model input containing absolute position anchors.

        Returns:
            Unified prediction preserving scene and padded-agent dimensions.
        """
        if isinstance(raw_output, dict):
            raw = raw_output["pred_trajs"]
            probabilities = raw_output["confidences"]
        else:
            raw = raw_output.unsqueeze(-3)
            probabilities = None
        prediction = {
            "trajectories": self.prediction_head.position(raw),
            "probabilities": probabilities,
            "covariances": self.prediction_head.covariance(raw),
        }
        if self.postprocessor is None:
            return prediction
        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
        )

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample."""
        if not isinstance(samples, dict):
            raise TypeError(
                f"{type(self).__name__} expects a scene-layout batch or one "
                "canonical sample."
            )
        if samples.get("layout") == "scene":
            return samples

        objects = samples.get("objects")
        if not isinstance(objects, (list, tuple)):
            raise TypeError("A canonical sample must contain an objects list.")
        selected_indices = [
            index
            for index, obj in enumerate(objects)
            if "use_as_past" not in obj or bool(obj["use_as_past"])
        ]
        selected_objects = [objects[index] for index in selected_indices]
        if not selected_objects:
            raise ValueError("The canonical sample contains no usable objects.")

        sample_id = samples.get("sample_id", samples.get("scenario_id"))
        return {
            "layout": "scene",
            "samples": [samples],
            "objects": [selected_objects],
            "selected_indices": [selected_indices],
            "num_objects": [len(objects)],
            "num_agents": [len(selected_objects)],
            "sample_ids": [sample_id],
            "scenario_ids": [samples.get("scenario_id")],
            "scene_ids": [samples.get("scene_id")],
        }

    @staticmethod
    def _flatten_valid_track_ids(track_ids_by_scene, agent_mask):
        """Select track IDs in flattened valid-agent tensor order."""
        valid = agent_mask.detach().to(device="cpu", dtype=torch.bool)
        track_ids = []
        for scene_index, scene_track_ids in enumerate(track_ids_by_scene):
            for agent_index, track_id in enumerate(scene_track_ids):
                if bool(valid[scene_index, agent_index]):
                    track_ids.append(track_id)
        return track_ids

    @torch.no_grad()
    def predict(self, samples):
        """Predict a scene batch or one canonical scene sample.

        Args:
            samples: SceneLoader batch or canonical scene dictionary.

        Returns:
            Flat CPU prediction aligned with valid-agent track IDs.
        """
        batch = self.prepare_batch(samples)
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        inputs = self._move_to_device(model_batch["input"], device)
        was_training = self.training
        self.eval()
        try:
            raw_output = self.forward(inputs)
            output = self.postprocess(raw_output, inputs)
        finally:
            self.train(was_training)

        agent_mask = inputs["agent_mask"]
        prediction = {
            "trajectories": output["trajectories"][agent_mask],
            "probabilities": (
                None
                if output["probabilities"] is None
                else output["probabilities"][agent_mask]
            ),
            "covariances": (
                None
                if output["covariances"] is None
                else output["covariances"][agent_mask]
            ),
            "track_ids": self._flatten_valid_track_ids(
                model_batch["metadata"]["track_ids"],
                agent_mask,
            ),
        }
        return self._move_to_device(prediction, torch.device("cpu"))
