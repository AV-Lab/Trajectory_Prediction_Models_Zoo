#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Direct GCN and GAT trajectory predictors over geometric agent graphs."""

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import DirectMLPDecoder


class _BaseGNN(BaseModel):
    """Shared scene pipeline for direct agent-interaction GNN predictors.

    A registered trajectory encoder converts each valid agent's observed
    displacement history into a node embedding. A registered sparse graph
    encoder then exchanges information over topology produced independently
    for each scene. The resulting contextual node representation is decoded
    directly into one or more future displacement trajectories.

    Concrete ``GCNModel`` and ``GATModel`` classes share this complete model
    pipeline. Their YAML specifications restrict which interaction encoder can
    be supplied, so a GCN checkpoint cannot silently instantiate a GAT.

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
        self.decoder = DirectMLPDecoder(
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
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len) != self.obs_len - 1
        ):
            raise ValueError(
                "trajectory_encoder.obs_len must equal model obs_len - 1."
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
        tensors = {
            "obs_traj": torch.zeros(
                batch_size, max_agents, self.obs_len, self.input_dim
            ),
            "obs_disp": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len - 1,
                self.input_dim,
            ),
            "obs_mask": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len,
                dtype=torch.bool,
            ),
            "last_position": torch.zeros(
                batch_size, max_agents, self.input_dim
            ),
            "future_traj": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "future_disp": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "future_mask": torch.zeros(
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
                for key in (
                    "obs_traj",
                    "obs_disp",
                    "obs_mask",
                    "last_position",
                ):
                    tensors[key][scene_index, agent_index] = processed[key]
                if "future_disp" in processed:
                    for key in (
                        "future_traj",
                        "future_disp",
                        "future_mask",
                    ):
                        tensors[key][scene_index, agent_index] = processed[key]
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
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
            tensors["future_mask"]
            & agent_mask.unsqueeze(-1)
            & target_agent.unsqueeze(-1)
        )
        model_batch = dict(batch)
        model_batch["input"] = {
            "obs_disp": tensors["obs_disp"],
            "obs_mask": tensors["obs_mask"],
            "agent_mask": agent_mask,
            "target_agent": target_agent,
            "last_position": tensors["last_position"],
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

    def _encode_nodes(self, inputs):
        """Encode histories and exchange sparse graph messages.

        Args:
            inputs: Model inputs containing displacement histories and graphs.

        Returns:
            Contextual node embeddings shaped ``[B,N,hidden_dim]``.
        """
        obs_disp = inputs["obs_disp"]
        obs_mask = inputs["obs_mask"]
        step_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        motion = self.trajectory_encoder(obs_disp, step_mask)
        return self.interaction_encoder(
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

    def postprocess(self, raw_output, model_input):
        """Convert predicted displacements to absolute trajectories.

        Args:
            raw_output: Single-mode tensor or multimodal prediction dictionary.
            model_input: Input dictionary containing absolute anchors.

        Returns:
            Output structure with absolute mean-position channels.
        """
        return self.postprocessor.process(
            raw_output,
            model_input["last_position"],
        )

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

    @staticmethod
    def _position_covariances(raw):
        """Convert displacement uncertainty to position covariance.

        Args:
            raw: Head output shaped ``[...,T,C]``.

        Returns:
            Cumulative covariance matrices, or ``None`` for point output.
        """
        if raw.size(-1) == 2:
            return None
        if raw.size(-1) == 4:
            variance = torch.exp(raw[..., 2:4].clamp(-20.0, 20.0))
            return torch.cumsum(torch.diag_embed(variance), dim=-3)
        scale_x = torch.exp(raw[..., 2].clamp(-20.0, 20.0))
        scale_y = torch.exp(raw[..., 3].clamp(-20.0, 20.0))
        correlation = torch.tanh(raw[..., 4])
        covariance = torch.stack(
            [
                scale_x.square(),
                correlation * scale_x * scale_y,
                correlation * scale_x * scale_y,
                scale_y.square(),
            ],
            dim=-1,
        ).reshape(*raw.shape[:-1], 2, 2)
        return torch.cumsum(covariance, dim=-3)

    def _format_prediction(self, raw_output, inputs):
        """Format raw model output as the public scene prediction contract.

        Args:
            raw_output: Single-mode tensor or multimodal prediction dictionary.
            inputs: Model inputs containing anchors and valid-agent mask.

        Returns:
            Dictionary containing trajectories, probabilities, and covariances.
        """
        agent_mask = inputs["agent_mask"]
        if isinstance(raw_output, dict):
            raw = raw_output["pred_trajs"]
            probabilities = raw_output["confidences"]
        else:
            raw = raw_output.unsqueeze(-3)
            probabilities = torch.ones(
                *raw.shape[:-3],
                1,
                device=raw.device,
                dtype=raw.dtype,
            )
        absolute = self.postprocessor.process(
            raw,
            inputs["last_position"],
        )
        mask = agent_mask.to(device=raw.device, dtype=raw.dtype)
        absolute = absolute * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        probabilities = probabilities * mask.unsqueeze(-1)
        covariances = self._position_covariances(raw)
        if covariances is not None:
            covariances = covariances * mask.unsqueeze(
                -1
            ).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return {
            "trajectories": absolute[..., :2],
            "probabilities": probabilities,
            "covariances": covariances,
        }

    @torch.no_grad()
    def predict(self, sample):
        """Predict trajectories for one raw scene dictionary.

        Args:
            sample: Scene containing an ``objects`` list.

        Returns:
            Public prediction dictionary shaped ``[1,N,K,T,...]``.
        """
        if not isinstance(sample, dict):
            raise TypeError(f"{type(self).__name__}.predict expects a dict.")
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
        prediction = self._format_prediction(raw_output, inputs)
        self.train(was_training)
        return prediction


class GCNModel(_BaseGNN):
    """Direct trajectory model using normalized graph convolution.

    Agent histories become graph nodes, geometric topology determines directed
    message flow, and a configured ``GCNEncoder`` produces the contextual node
    features consumed by the shared direct MLP trajectory decoder.
    """


class GATModel(_BaseGNN):
    """Direct trajectory model using edge-aware graph attention.

    Agent histories become graph nodes and the configured ``GATEncoder`` uses
    relative displacement and distance attributes when weighting incoming
    neighbours before direct future-trajectory decoding.
    """
