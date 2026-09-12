#!/usr/bin/env python3
"""GRIP++ interaction-aware point and bivariate trajectory prediction."""

import copy

import torch
import torch.nn as nn

from models.base_model import BaseModel


class _GRIPSeq2Seq(nn.Module):
    """One official-style GRU encoder-decoder displacement predictor."""

    def __init__(
        self,
        graph_feature_dim,
        displacement_dim,
        hidden_dim,
        num_layers,
        dropout,
        prediction_head,
    ):
        """Initialize one independent trajectory predictor.

        Args:
            graph_feature_dim: Graph-encoder feature dimension.
            displacement_dim: Decoder input and output displacement dimension.
            hidden_dim: Encoder and decoder GRU hidden dimension.
            num_layers: Number of stacked GRU layers.
            dropout: Dropout before output projection.
            prediction_head: Point or bivariate projection from hidden state.

        Returns:
            None.
        """
        super().__init__()
        self.graph_feature_dim = int(graph_feature_dim)
        self.displacement_dim = int(displacement_dim)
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
            input_size=self.displacement_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.output_dropout = nn.Dropout(self.dropout_probability)

    def _validate_parameters(self):
        """Validate recurrent dimensions, dropout, and prediction head.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.graph_feature_dim,
            self.displacement_dim,
            self.hidden_dim,
            self.num_layers,
        ) <= 0:
            raise ValueError("GRIP++ recurrent dimensions must be positive.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.prediction_head is None:
            raise ValueError("GRIP++ requires a prediction head.")
        if getattr(self.prediction_head, "trajectory_level", False):
            raise ValueError("GRIP++ does not support trajectory-level heads.")
        if int(self.prediction_head.input_dim) != self.hidden_dim:
            raise ValueError(
                "prediction_head.input_dim must equal decoder hidden_dim."
            )
        if int(self.prediction_head.output_dim) not in {
            self.displacement_dim,
            5,
        }:
            raise ValueError(
                "GRIP++ requires a point or bivariate Gaussian head."
            )

    def forward(self, graph_history, last_displacement, pred_len, agent_mask):
        """Autoregressively predict displacements with residual increments.

        Args:
            graph_history: Encoded histories shaped ``[B,N,T,C]``.
            last_displacement: Final observed displacement shaped ``[B,N,2]``.
            pred_len: Number of future displacements to predict.
            agent_mask: Valid-agent mask shaped ``[B,N]``.

        Returns:
            Point displacements ``[B,N,pred_len,2]`` or bivariate parameters
            ``[B,N,pred_len,5]``.
        """
        batch_size, num_agents, time_steps, feature_dim = graph_history.shape
        history = graph_history.reshape(
            batch_size * num_agents,
            time_steps,
            feature_dim,
        )
        _, hidden = self.encoder(history)
        decoder_input = last_displacement.reshape(-1, self.displacement_dim)
        flat_mask = agent_mask.reshape(-1, 1).to(dtype=torch.bool)
        predictions = []
        for _ in range(int(pred_len)):
            decoded, updated_hidden = self.decoder(
                decoder_input.unsqueeze(1),
                hidden,
            )
            step_parameters = self.prediction_head(
                self.output_dropout(decoded[:, 0])
            )
            displacement_change = self.prediction_head.position(step_parameters)
            displacement = decoder_input + displacement_change
            displacement = torch.where(
                flat_mask,
                displacement,
                torch.zeros_like(displacement),
            )
            hidden = torch.where(
                flat_mask.unsqueeze(0),
                updated_hidden,
                hidden,
            )
            if int(self.prediction_head.output_dim) == self.displacement_dim:
                step_prediction = displacement
            else:
                step_prediction = torch.cat(
                    (displacement, step_parameters[..., self.displacement_dim:]),
                    dim=-1,
                )
            step_prediction = torch.where(
                flat_mask,
                step_prediction,
                torch.zeros_like(step_prediction),
            )
            predictions.append(step_prediction)
            decoder_input = displacement
        return torch.stack(predictions, dim=1).view(
            batch_size,
            num_agents,
            int(pred_len),
            int(self.prediction_head.output_dim),
        )


class GRIPPlusPlus(BaseModel):
    """Predict all scene agents with GRIP++ graph encoding and GRU decoding.

    Each scene is represented by observed per-agent displacements and one dense
    spatial graph built from the last observed positions. A GRIP-specific
    interaction encoder alternates spatial graph operations with temporal
    convolutions. Three independently parameterized GRU encoder-decoder
    predictors then autoregressively estimate future displacements, including
    the paper's per-step residual connection. Point predictions are averaged
    in displacement space. Bivariate predictions are combined into one
    Gaussian by matching the ensemble's first two moments.

    GRIP++ has no map branch and produces one point or bivariate trajectory.
    ``max_hop=1`` follows the paper equation; ``max_hop=2`` follows the released
    implementation.

    Args:
        prediction_head: Point or bivariate projection copied into each decoder.
        interaction_preprocessor: Direct spatial-graph constructor.
        interaction_encoder: GRIP++ dense graph-temporal encoder.
        obs_len: Number of observed positions.
        pred_len: Number of future positions.
        input_dim: Coordinate/displacement dimension; must be two.
        max_hop: Maximum fixed graph hop, either one or two.
        decoder_hidden_dim: Encoder and decoder GRU hidden dimension.
        decoder_num_layers: Number of stacked encoder and decoder GRU layers.
        decoder_dropout: Dropout before decoder output projection.
        ensemble_size: Number of independent Seq2Seq predictors to average.
        preprocessor: Per-agent displacement preprocessor.
        postprocessor: Displacement-to-absolute trajectory postprocessor.

    Input:
        Scene-layout loader batches containing selected object dictionaries.

    Returns:
        Point displacements ``[B,M,pred_len,2]`` or bivariate parameters
        ``[B,M,pred_len,5]``.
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
            prediction_head: Point or bivariate displacement projection.
            interaction_preprocessor: Direct spatial-graph constructor.
            interaction_encoder: Dense GRIP++ interaction encoder.
            obs_len: Number of observed positions.
            pred_len: Number of future positions.
            input_dim: Coordinate/displacement dimension.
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
        self.output_dim = int(prediction_head.output_dim)
        self._validate_parameters()
        self.max_agents = int(self.interaction_encoder.max_agents)
        self.predictors = nn.ModuleList(
            _GRIPSeq2Seq(
                graph_feature_dim=self.interaction_encoder.embedding_dim,
                displacement_dim=self.input_dim,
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
            raise ValueError("GRIP++ does not support trajectory-level heads.")
        if int(self.prediction_head.output_dim) not in {2, 5}:
            raise ValueError(
                "GRIP++ requires a point or bivariate Gaussian head."
            )
        if (
            int(self.prediction_head.output_dim) == 5
            and not callable(getattr(self.prediction_head, "covariance", None))
        ):
            raise TypeError(
                "The GRIP++ bivariate head must expose covariance()."
            )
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
        scenes = batch.get("objects")
        samples = batch.get("samples")
        selected_indices = batch.get("selected_indices")
        if not isinstance(scenes, (list, tuple)):
            raise TypeError("Scene batches must contain an objects list.")
        if not isinstance(samples, (list, tuple)):
            raise TypeError("Scene batches must contain their canonical samples.")
        if len(samples) != len(scenes):
            raise ValueError("Scene objects and canonical samples must align.")
        if not isinstance(selected_indices, (list, tuple)):
            raise TypeError("Scene batches must contain selected_indices.")
        if len(selected_indices) != len(scenes):
            raise ValueError("selected_indices must contain one entry per scene.")

        raw_scenes = []
        for scene_index, (sample, scene, indices) in enumerate(
            zip(samples, scenes, selected_indices)
        ):
            if not isinstance(sample, dict):
                raise TypeError("Every canonical sample must be a dictionary.")
            raw_objects = sample.get("objects")
            if not isinstance(raw_objects, (list, tuple)):
                raise TypeError("Every canonical sample must contain objects.")
            if not isinstance(scene, (list, tuple)):
                raise TypeError("Every scene must contain an objects list.")
            if not isinstance(indices, (list, tuple)):
                raise TypeError("Every selected_indices entry must be a list.")
            if len(indices) != len(scene):
                raise ValueError(
                    "Scene {} objects and selected indices do not align.".format(
                        scene_index
                    )
                )
            raw_scenes.append(raw_objects)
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
            "obs_displacement": torch.zeros(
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
                tensors["obs_displacement"][scene_index, agent_index, 1:] = (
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
                    obj["target_agent"]
                )
        tensors["obs_displacement"] *= tensors["obs_mask"].unsqueeze(-1)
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
            "obs_displacement": tensors["obs_displacement"],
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
                [self._required_track_id(obj) for obj in scene]
                for scene in scenes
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

    @staticmethod
    def _moment_match_bivariate(member_outputs, prediction_head):
        """Approximate an equal-weight Gaussian ensemble by one Gaussian."""
        if member_outputs.dim() < 3 or member_outputs.size(-1) != 5:
            raise ValueError(
                "Bivariate ensemble outputs must have shape [E,...,5]."
            )
        means = prediction_head.position(member_outputs)
        member_covariances = prediction_head.covariance(member_outputs)
        if member_covariances is None:
            raise TypeError("The bivariate prediction head returned no covariance.")

        mean = means.mean(dim=0)
        centered = means - mean.unsqueeze(0)
        between_member = centered.unsqueeze(-1) * centered.unsqueeze(-2)
        covariance = (member_covariances + between_member).mean(dim=0)

        log_variance_x = torch.log(
            covariance[..., 0, 0].clamp_min(torch.finfo(covariance.dtype).tiny)
        ).clamp(
            min=float(prediction_head.min_log_var),
            max=float(prediction_head.max_log_var),
        )
        log_variance_y = torch.log(
            covariance[..., 1, 1].clamp_min(torch.finfo(covariance.dtype).tiny)
        ).clamp(
            min=float(prediction_head.min_log_var),
            max=float(prediction_head.max_log_var),
        )
        standard_deviation_product = torch.exp(
            0.5 * (log_variance_x + log_variance_y)
        )
        correlation_limit = 1.0 - float(prediction_head.rho_epsilon)
        correlation = (
            covariance[..., 0, 1] / standard_deviation_product
        ).clamp(min=-correlation_limit, max=correlation_limit)
        return torch.cat(
            (
                mean,
                log_variance_x.unsqueeze(-1),
                log_variance_y.unsqueeze(-1),
                correlation.unsqueeze(-1),
            ),
            dim=-1,
        )

    def _ensemble_prediction_head(self):
        """Return the identically configured head owned by the first member."""
        return self.predictors[0].prediction_head

    def forward(self, inputs):
        """Encode interactions and combine the decoder ensemble.

        Args:
            inputs: Preprocessed GRIP++ input dictionary.

        Returns:
            Point displacements ``[B,M,pred_len,2]`` or moment-matched
            bivariate parameters ``[B,M,pred_len,5]``.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError("GRIP++ pred_len must match its configuration.")
        agent_mask = inputs["agent_mask"].to(dtype=torch.bool)
        graph_history = self.interaction_encoder(
            displacement_history=inputs["obs_displacement"],
            graph_features=inputs["graph_features"],
            agent_mask=agent_mask,
            max_hop=self.max_hop,
        )
        last_displacement = inputs["obs_displacement"][:, :, -1]
        predictions = [
            predictor(
                graph_history,
                last_displacement,
                pred_len,
                agent_mask,
            )
            for predictor in self.predictors
        ]
        member_outputs = torch.stack(predictions, dim=0)
        if self.output_dim == self.input_dim:
            return member_outputs.mean(dim=0)
        return self._moment_match_bivariate(
            member_outputs,
            self._ensemble_prediction_head(),
        )

    def postprocess(self, raw_output, model_input):
        """Integrate predicted displacements into absolute future positions.

        Args:
            raw_output: Point displacements ``[B,M,T,2]`` or bivariate
                parameters ``[B,M,T,5]``.
            model_input: Input dictionary containing final observed positions.

        Returns:
            Unified absolute predictions with optional covariance.
        """
        probabilities = torch.ones(
            *raw_output.shape[:2],
            1,
            device=raw_output.device,
            dtype=raw_output.dtype,
        )
        if raw_output.size(-1) == 2:
            trajectories = raw_output
            covariances = None
        elif raw_output.size(-1) == 5:
            prediction_head = self._ensemble_prediction_head()
            trajectories = prediction_head.position(raw_output)
            covariances = prediction_head.covariance(raw_output).unsqueeze(-4)
        else:
            raise ValueError("Unexpected GRIP++ prediction-head output size.")
        return self.postprocessor.process(
            {
                "trajectories": trajectories.unsqueeze(-3),
                "probabilities": probabilities,
                "covariances": covariances,
            },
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
        if isinstance(value, tuple):
            return tuple(cls._move_to_device(item, device) for item in value)
        return value

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample."""
        if not isinstance(samples, dict):
            raise TypeError(
                "GRIPPlusPlus expects a scene-layout batch or one canonical "
                "sample."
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
    def _required_track_id(obj):
        """Return a real track identifier without fabricating alignment."""
        if "track_id" not in obj or obj["track_id"] is None:
            raise KeyError("Every GRIP++ object must contain track_id.")
        return obj["track_id"]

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
        """Predict for a scene batch or one canonical scene sample.

        Args:
            samples: SceneLoader batch or canonical scene sample.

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
            "probabilities": output["probabilities"][agent_mask],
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
