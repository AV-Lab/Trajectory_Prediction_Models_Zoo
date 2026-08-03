#!/usr/bin/env python3
"""GRIP++ deterministic interaction-aware trajectory prediction."""

import copy

import torch
import torch.nn as nn

from models.base_model import BaseModel


class _GRIPSeq2Seq(nn.Module):
    """One official-style GRU encoder-decoder velocity predictor."""

    def __init__(
        self,
        graph_feature_dim,
        velocity_dim,
        hidden_dim,
        num_layers,
        dropout,
        prediction_head,
    ):
        """Initialize one independent trajectory predictor.

        Args:
            graph_feature_dim: Graph-encoder feature dimension.
            velocity_dim: Decoder input and output velocity dimension.
            hidden_dim: Encoder and decoder GRU hidden dimension.
            num_layers: Number of stacked GRU layers.
            dropout: Dropout before output projection.
            prediction_head: Point projection from hidden state to velocity.

        Returns:
            None.
        """
        super().__init__()
        self.graph_feature_dim = int(graph_feature_dim)
        self.velocity_dim = int(velocity_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_probability = float(dropout)
        self.prediction_head = prediction_head
        self._validate_parameters()
        self.encoder = nn.GRU(
            input_size=self.graph_feature_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.decoder = nn.GRU(
            input_size=self.velocity_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.output_dropout = nn.Dropout(self.dropout_probability)

    def _validate_parameters(self):
        """Validate recurrent dimensions, dropout, and point head.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.graph_feature_dim,
            self.velocity_dim,
            self.hidden_dim,
            self.num_layers,
        ) <= 0:
            raise ValueError("GRIP++ recurrent dimensions must be positive.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.prediction_head is None:
            raise ValueError("GRIP++ requires a point prediction head.")
        if getattr(self.prediction_head, "trajectory_level", False):
            raise ValueError("GRIP++ supports only point heads.")
        if int(self.prediction_head.input_dim) != self.hidden_dim:
            raise ValueError(
                "prediction_head.input_dim must equal decoder hidden_dim."
            )
        if int(self.prediction_head.output_dim) != self.velocity_dim:
            raise ValueError("GRIP++ point-head output must match velocity_dim.")

    def forward(self, graph_history, last_velocity, pred_len, agent_mask):
        """Autoregressively predict velocities with residual increments.

        Args:
            graph_history: Encoded histories shaped ``[B,N,T,C]``.
            last_velocity: Final observed velocities shaped ``[B,N,2]``.
            pred_len: Number of future velocities to predict.
            agent_mask: Valid-agent mask shaped ``[B,N]``.

        Returns:
            Future velocities shaped ``[B,N,pred_len,2]``.
        """
        batch_size, num_agents, time_steps, feature_dim = graph_history.shape
        history = graph_history.reshape(
            batch_size * num_agents,
            time_steps,
            feature_dim,
        )
        _, hidden = self.encoder(history)
        decoder_input = last_velocity.reshape(-1, self.velocity_dim)
        flat_mask = agent_mask.reshape(-1, 1).to(dtype=torch.bool)
        predictions = []
        for _ in range(int(pred_len)):
            decoded, updated_hidden = self.decoder(
                decoder_input.unsqueeze(1),
                hidden,
            )
            velocity_change = self.prediction_head(
                self.output_dropout(decoded[:, 0])
            )
            velocity = decoder_input + velocity_change
            velocity = torch.where(flat_mask, velocity, torch.zeros_like(velocity))
            hidden = torch.where(
                flat_mask.unsqueeze(0),
                updated_hidden,
                hidden,
            )
            predictions.append(velocity)
            decoder_input = velocity
        return torch.stack(predictions, dim=1).view(
            batch_size,
            num_agents,
            int(pred_len),
            self.velocity_dim,
        )


class GRIPPlusPlus(BaseModel):
    """Predict all scene agents with GRIP++ graph encoding and GRU decoding.

    Each scene is represented by observed per-agent velocities and one dense
    spatial graph built from the last observed positions. A GRIP-specific
    interaction encoder alternates spatial graph operations with temporal
    convolutions. Three independently parameterized GRU encoder-decoder
    predictors then autoregressively estimate future velocities, including the
    paper's per-step velocity-residual connection. Their outputs are averaged
    in velocity space and integrated from the final observed positions.

    GRIP++ has no map branch and produces one deterministic point trajectory.
    ``max_hop=1`` follows the paper equation; ``max_hop=2`` follows the released
    implementation.

    Args:
        prediction_head: Point projection used independently by each decoder.
        interaction_preprocessor: Direct spatial-graph constructor.
        interaction_encoder: GRIP++ dense graph-temporal encoder.
        obs_len: Number of observed positions.
        pred_len: Number of future positions.
        input_dim: Coordinate/velocity dimension; must be two.
        max_hop: Maximum fixed graph hop, either one or two.
        decoder_hidden_dim: Encoder and decoder GRU hidden dimension.
        decoder_num_layers: Number of stacked encoder and decoder GRU layers.
        decoder_dropout: Dropout before decoder output projection.
        ensemble_size: Number of independent Seq2Seq predictors to average.
        preprocessor: Per-agent displacement preprocessor.
        postprocessor: Velocity-to-absolute trajectory postprocessor.

    Input:
        Scene-layout loader batches containing selected object dictionaries.

    Returns:
        Future velocity tensor shaped ``[B,M,pred_len,2]``.
    """

    def __init__(
        self,
        prediction_head,
        interaction_preprocessor,
        interaction_encoder,
        obs_len,
        pred_len,
        input_dim,
        max_hop,
        decoder_hidden_dim,
        decoder_num_layers,
        decoder_dropout,
        ensemble_size,
        preprocessor,
        postprocessor,
    ):
        """Initialize the graph encoder and independent trajectory predictors.

        Args:
            prediction_head: Point velocity projection.
            interaction_preprocessor: Direct spatial-graph constructor.
            interaction_encoder: Dense GRIP++ interaction encoder.
            obs_len: Number of observed positions.
            pred_len: Number of future positions.
            input_dim: Coordinate/velocity dimension.
            max_hop: Maximum graph hop, one or two.
            decoder_hidden_dim: GRU hidden dimension.
            decoder_num_layers: Number of GRU layers.
            decoder_dropout: Output dropout probability.
            ensemble_size: Number of independent predictors.
            preprocessor: Per-agent displacement preprocessor.
            postprocessor: Absolute-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.max_hop = int(max_hop)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.decoder_num_layers = int(decoder_num_layers)
        self.decoder_dropout = float(decoder_dropout)
        self.ensemble_size = int(ensemble_size)
        self._validate_parameters()
        self.max_agents = int(self.interaction_encoder.max_agents)
        self.predictors = nn.ModuleList(
            _GRIPSeq2Seq(
                graph_feature_dim=self.interaction_encoder.embedding_dim,
                velocity_dim=self.input_dim,
                hidden_dim=self.decoder_hidden_dim,
                num_layers=self.decoder_num_layers,
                dropout=self.decoder_dropout,
                prediction_head=copy.deepcopy(self.prediction_head),
            )
            for _ in range(self.ensemble_size)
        )
        del self.prediction_head

    def _validate_parameters(self):
        """Validate dimensions and composed component contracts.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError("GRIP++ requires a prediction_head.")
        if self.interaction_preprocessor is None:
            raise ValueError("GRIP++ requires an interaction_preprocessor.")
        if self.interaction_encoder is None:
            raise ValueError("GRIP++ requires an interaction_encoder.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("GRIP++ requires trajectory pre- and postprocessors.")
        if self.obs_len < 2 or self.pred_len <= 0:
            raise ValueError("obs_len must be at least two and pred_len positive.")
        if self.input_dim != 2:
            raise ValueError("GRIP++ requires input_dim=2.")
        if min(
            self.decoder_hidden_dim,
            self.decoder_num_layers,
            self.ensemble_size,
        ) <= 0:
            raise ValueError("GRIP++ decoder dimensions must be positive.")
        if not 0.0 <= self.decoder_dropout < 1.0:
            raise ValueError("decoder_dropout must be in [0,1).")
        if int(self.interaction_encoder.input_dim) != self.input_dim:
            raise ValueError(
                "interaction_encoder.input_dim must match model input_dim."
            )
        if getattr(self.prediction_head, "trajectory_level", False):
            raise ValueError("GRIP++ supports only the point head.")
        if int(self.prediction_head.output_dim) != 2:
            raise ValueError("GRIP++ supports only the point head.")
        if int(self.prediction_head.input_dim) != self.decoder_hidden_dim:
            raise ValueError(
                "prediction_head.input_dim must equal decoder_hidden_dim."
            )

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect selected scenes and original source indices.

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
            selected_indices = [list(range(len(scene))) for scene in scenes]
        return raw_scenes, scenes, selected_indices

    def _collect_agent_tensors(self, scenes):
        """Preprocess agents into fixed-capacity GRIP++ tensors.

        Args:
            scenes: Selected object dictionaries grouped by scene.

        Returns:
            Dictionary containing observed/future tensors and validity masks.
        """
        batch_size = len(scenes)
        scene_shape = (batch_size, self.max_agents)
        tensors = {
            "obs_velocity": torch.zeros(
                *scene_shape, self.obs_len, self.input_dim
            ),
            "obs_mask": torch.zeros(
                *scene_shape, self.obs_len, dtype=torch.bool
            ),
            "last_position": torch.zeros(*scene_shape, self.input_dim),
            "future_disp": torch.zeros(
                *scene_shape, self.pred_len, self.input_dim
            ),
            "future_traj": torch.zeros(
                *scene_shape, self.pred_len, self.input_dim
            ),
            "future_mask": torch.zeros(
                *scene_shape, self.pred_len, dtype=torch.bool
            ),
            "agent_mask": torch.zeros(*scene_shape, dtype=torch.bool),
            "target_agent": torch.zeros(*scene_shape, dtype=torch.bool),
        }
        for scene_index, objects in enumerate(scenes):
            if len(objects) > self.max_agents:
                raise ValueError(
                    f"Scene has {len(objects)} agents, exceeding "
                    f"max_agents={self.max_agents}."
                )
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
                tensors["obs_velocity"][scene_index, agent_index, 1:] = (
                    processed["obs_disp"]
                )
                tensors["obs_mask"][scene_index, agent_index] = processed[
                    "obs_mask"
                ]
                tensors["last_position"][scene_index, agent_index] = processed[
                    "last_position"
                ]
                if "future_disp" in processed:
                    for key in ("future_disp", "future_traj", "future_mask"):
                        tensors[key][scene_index, agent_index] = processed[key]
                tensors["agent_mask"][scene_index, agent_index] = True
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
        tensors["obs_velocity"] *= tensors["obs_mask"].unsqueeze(-1)
        return tensors

    def _prepare_graphs(self, last_position, agent_mask, num_agents):
        """Build and pad one direct spatial graph per scene.

        Args:
            last_position: Padded current positions shaped ``[B,M,2]``.
            agent_mask: Padded valid-agent mask shaped ``[B,M]``.
            num_agents: Unpadded selected-agent counts.

        Returns:
            Dictionary with ``spatial_adjacency [B,M,M]``.
        """
        batch_size = last_position.size(0)
        adjacency = last_position.new_zeros(
            batch_size,
            self.max_agents,
            self.max_agents,
        )
        for scene_index, count in enumerate(num_agents):
            graph = self.interaction_preprocessor(
                last_position[scene_index, :count],
                agent_mask[scene_index, :count],
            )
            adjacency[scene_index, :count, :count] = graph[
                "spatial_adjacency"
            ]
        return {"spatial_adjacency": adjacency}

    def preprocess(self, batch):
        """Convert a scene-layout batch into GRIP++ inputs and targets.

        Args:
            batch: Scene-layout loader dictionary.

        Returns:
            Copy of ``batch`` containing model ``input``, ``output``, and
            alignment ``metadata``.
        """
        if not isinstance(batch, dict):
            raise TypeError("GRIPPlusPlus.preprocess expects a dict.")
        if batch.get("layout") != "scene":
            raise ValueError("GRIPPlusPlus expects scene layout.")
        raw_scenes, scenes, selected_indices = self._collect_scene_objects(batch)
        num_agents = [len(scene) for scene in scenes]
        tensors = self._collect_agent_tensors(scenes)
        graph_features = self._prepare_graphs(
            tensors["last_position"],
            tensors["agent_mask"],
            num_agents,
        )
        training_mask = (
            tensors["future_mask"]
            & tensors["agent_mask"].unsqueeze(-1)
            & tensors["target_agent"].unsqueeze(-1)
        )
        model_batch = dict(batch)
        model_batch["input"] = {
            "obs_velocity": tensors["obs_velocity"],
            "obs_mask": tensors["obs_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "graph_features": graph_features,
            "pred_len": self.pred_len,
        }
        model_batch["output"] = {
            "target": tensors["future_disp"],
            "mask": training_mask,
            "future_traj": tensors["future_traj"],
            "future_disp": tensors["future_disp"],
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "target_agent": tensors["target_agent"],
            "agent_mask": tensors["agent_mask"],
        }
        model_batch["metadata"] = {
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
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": [len(scene) for scene in raw_scenes],
        }
        return model_batch

    def forward(self, inputs):
        """Encode interactions and predict averaged future velocities.

        Args:
            inputs: Preprocessed GRIP++ input dictionary.

        Returns:
            Future velocity tensor shaped ``[B,M,pred_len,2]``.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError("GRIP++ pred_len must match its configuration.")
        agent_mask = inputs["agent_mask"].to(dtype=torch.bool)
        graph_history = self.interaction_encoder(
            velocity_history=inputs["obs_velocity"],
            graph_features=inputs["graph_features"],
            agent_mask=agent_mask,
            max_hop=self.max_hop,
        )
        last_velocity = inputs["obs_velocity"][:, :, -1]
        predictions = [
            predictor(
                graph_history,
                last_velocity,
                pred_len,
                agent_mask,
            )
            for predictor in self.predictors
        ]
        return torch.stack(predictions, dim=0).mean(dim=0)

    def postprocess(self, raw_output, model_input):
        """Integrate predicted velocities into absolute future positions.

        Args:
            raw_output: Predicted velocities shaped ``[B,M,T,2]``.
            model_input: Input dictionary containing final observed positions.

        Returns:
            Absolute positions shaped ``[B,M,T,2]``.
        """
        return self.postprocessor.process(
            raw_output,
            model_input["last_position"],
        )

    @classmethod
    def _move_to_device(cls, value, device):
        """Move tensors inside a nested structure to one device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Value with all contained tensors moved to ``device``.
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
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict one deterministic trajectory per agent in a raw scene.

        Args:
            sample: Scene dictionary containing an ``objects`` list.

        Returns:
            Public prediction dictionary shaped ``[1,N,1,T,...]``.
        """
        if not isinstance(sample, dict):
            raise TypeError("GRIPPlusPlus.predict expects a dict.")
        model_batch = self.preprocess({
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        })
        device = next(self.parameters()).device
        inputs = self._move_to_device(model_batch["input"], device)
        was_training = self.training
        self.eval()
        raw_output = self.forward(inputs)
        absolute = self.postprocess(raw_output, inputs)
        count = model_batch["metadata"]["num_agents"][0]
        trajectories = absolute[:, :count].unsqueeze(-3)
        probabilities = torch.ones(
            trajectories.size(0),
            trajectories.size(1),
            1,
            device=trajectories.device,
            dtype=trajectories.dtype,
        )
        self.train(was_training)
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": None,
        }
