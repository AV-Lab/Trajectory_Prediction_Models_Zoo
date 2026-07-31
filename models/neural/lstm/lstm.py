#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LSTM trajectory predictors with shared preprocessing and composition.

``_BaseTrajectoryLSTM`` owns the common track-layout preprocessing,
single-sample inference, trajectory-encoder invocation, prediction formatting,
and postprocessing pipeline. Its two concrete variants define independent
decoders:

- ``AutoregressiveLSTMModel`` recurrently predicts one displacement at a time.
- ``DirectLSTMModel`` predicts the complete multimodal future directly from
  the encoder's final hidden state.
"""

from abc import abstractmethod

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import (
    AutoregressiveLSTMDecoder,
    DirectMLPDecoder,
)


def _make_mlp(input_dim, output_dim, hidden_dim=None, num_layers=2, dropout=0.0):
    """Build a ReLU MLP with optional hidden-layer dropout.

    Args:
        input_dim: Number of input features.
        output_dim: Number of output features.
        hidden_dim: Number of hidden features, or ``input_dim`` when omitted.
        num_layers: Total number of linear layers.
        dropout: Dropout probability after hidden activations.

    Returns:
        A single linear layer or a sequential MLP.
    """
    hidden_dim = int(hidden_dim if hidden_dim is not None else input_dim)
    num_layers = int(num_layers)
    if num_layers < 1:
        raise ValueError("decoder_num_layers must be at least 1.")
    if num_layers == 1:
        return nn.Linear(input_dim, output_dim)

    layers = []
    current_dim = input_dim
    for _ in range(num_layers - 1):
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class _BaseTrajectoryLSTM(BaseModel):
    """Shared preprocessing, trajectory encoding, and inference contract.

    The base model owns no neural trajectory-encoding architecture. A
    registered ``trajectory_encoder`` component receives masked observation
    displacements and returns one embedding per retained track. Concrete
    models decide how that embedding initializes or conditions their decoder.
    """

    _OBSERVATION_FIELDS = (
        "obs_traj",
        "obs_disp",
        "obs_mask",
        "last_position",
    )
    _FUTURE_FIELDS = (
        "future_traj",
        "future_disp",
        "future_mask",
    )

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        preprocessor,
        postprocessor,
    ):
        """Initialize shared trajectory preprocessing and composition.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Encodes masked observed displacements into one
                vector per track.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            input_dim: Coordinate or displacement feature dimension.
            preprocessor: Converts raw trajectories into fixed-size tensors.
            postprocessor: Converts predicted displacements to trajectories.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.input_dim = int(input_dim)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.output_dim = (
            None if prediction_head is None else prediction_head.output_dim
        )
        _BaseTrajectoryLSTM._validate_parameters(self)

    def _validate_parameters(self):
        """Validate configured shared LSTM parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError(
                f"{type(self).__name__} requires a prediction_head."
            )
        if self.trajectory_encoder is None:
            raise ValueError(
                f"{type(self).__name__} requires a trajectory_encoder."
            )
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least 2.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if int(self.trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError(
                "trajectory_encoder.input_dim must match model input_dim."
            )
        encoder_obs_len = getattr(
            self.trajectory_encoder,
            "obs_len",
            None,
        )
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len) != self.obs_len - 1
        ):
            raise ValueError(
                "trajectory_encoder.obs_len must equal model obs_len - 1 "
                "when encoding observation displacements."
            )

    def preprocess(self, batch):
        """Convert a raw track-layout batch into model tensors.

        Args:
            batch: Track-layout dictionary containing an ``objects`` list and
                optional identifiers.

        Returns:
            A copy of ``batch`` with model ``input``, training ``output``, and
            alignment ``metadata`` dictionaries.
        """
        def stack_or_empty(values, *shape, dtype=torch.float32):
            """Stack tensors or create an empty tensor with known dimensions.

            Args:
                values: Tensor sequence to stack.
                *shape: Trailing dimensions used when the sequence is empty.
                dtype: Data type of the empty fallback tensor.

            Returns:
                The stacked tensor or an empty ``[0, *shape]`` tensor.
            """
            if values:
                return torch.stack(values)
            return torch.empty(0, *shape, dtype=dtype)

        if self.preprocessor is None:
            raise ValueError(f"{type(self).__name__} requires a trajectory preprocessor.")
        if not isinstance(batch, dict):
            raise TypeError(f"{type(self).__name__}.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError(f"{type(self).__name__} expects the track dataloader layout.")

        objects = batch.get("objects", [])
        records = self._collect_records(objects)

        last_position = stack_or_empty(
            records["columns"]["last_position"],
            self.input_dim,
        )
        target_agent = torch.tensor(
            records["target_agent"],
            dtype=torch.bool,
        )
        future_disp = stack_or_empty(
            records["columns"]["future_disp"],
            self.pred_len,
            self.input_dim,
        )
        future_mask = stack_or_empty(
            records["columns"]["future_mask"],
            self.pred_len,
            dtype=torch.bool,
        )

        model_input = {
            "obs_traj": stack_or_empty(
                records["columns"]["obs_traj"],
                self.obs_len,
                self.input_dim,
            ),
            "obs_disp": stack_or_empty(
                records["columns"]["obs_disp"],
                self.obs_len - 1,
                self.input_dim,
            ),
            "obs_mask": stack_or_empty(
                records["columns"]["obs_mask"],
                self.obs_len,
                dtype=torch.bool,
            ),
            "last_position": last_position,
            "target_agent": target_agent,
            "use_as_context": torch.tensor(
                records["use_as_context"],
                dtype=torch.bool,
            ),
            "pred_len": self.pred_len,
        }
        model_output = {
            "target": future_disp.clone(),
            "mask": future_mask.clone(),
            "future_traj": stack_or_empty(
                records["columns"]["future_traj"],
                self.pred_len,
                self.input_dim,
            ),
            "future_disp": future_disp,
            "future_mask": future_mask,
            "last_position": last_position,
            "target_agent": target_agent,
        }

        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = model_output
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "ego_states": batch.get("ego_states", []),
            "track_ids": records["track_ids"],
            "class_names": records["class_names"],
            "selected_indices": records["selected_indices"],
            "num_objects": len(objects),
        }
        return model_batch

    def _collect_records(self, objects):
        """Preprocess usable objects and collect aligned per-agent records.

        Objects without usable history are skipped. Objects without future
        trajectories are retained with zero future values and a false future
        mask so the same path also supports inference-only track batches.

        Args:
            objects: Raw object dictionaries from a track-layout batch.

        Returns:
            Parallel trajectory columns, flags, identifiers, class names, and
            selected source indices for all retained objects.
        """
        fields = self._OBSERVATION_FIELDS + self._FUTURE_FIELDS
        columns = {field: [] for field in fields}
        target_agent, use_as_context = [], []
        track_ids, class_names, selected_indices = [], [], []

        for object_index, obj in enumerate(objects):
            if not bool(obj.get("use_as_past", True)):
                continue

            processed = self.preprocessor.process(
                past_traj=obj.get("past_traj", []),
                current_state=obj.get("current_state"),
                future_traj=obj.get("future_traj"),
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                continue

            for field in self._OBSERVATION_FIELDS:
                columns[field].append(processed[field])

            if all(field in processed for field in self._FUTURE_FIELDS):
                for field in self._FUTURE_FIELDS:
                    columns[field].append(processed[field])
            else:
                columns["future_traj"].append(
                    torch.zeros(self.pred_len, self.input_dim)
                )
                columns["future_disp"].append(
                    torch.zeros(self.pred_len, self.input_dim)
                )
                columns["future_mask"].append(
                    torch.zeros(self.pred_len, dtype=torch.bool)
                )

            target_agent.append(bool(obj.get("target_agent", True)))
            use_as_context.append(bool(obj.get("use_as_context", True)))
            track_ids.append(obj.get("track_id"))
            class_names.append(obj.get("agent_class"))
            selected_indices.append(object_index)

        return {
            "columns": columns,
            "target_agent": target_agent,
            "use_as_context": use_as_context,
            "track_ids": track_ids,
            "class_names": class_names,
            "selected_indices": selected_indices,
        }

    @torch.no_grad()
    def predict(self, samples):
        """Predict from one observed trajectory or a trajectory collection.

        The public inference input is a raw ``[T, input_dim]`` trajectory, a
        dense batch, or a variable-length collection. The returned dictionary
        contains trajectories, probabilities, and optional covariances.

        Args:
            samples: One ``[T, input_dim]`` trajectory, a dense trajectory
                batch, or a collection of variable-length trajectories.

        Returns:
            A dictionary containing absolute trajectory hypotheses,
            probabilities, and optional covariance matrices.
        """
        if self.preprocessor is None:
            raise ValueError(f"{type(self).__name__} requires a trajectory preprocessor.")

        if isinstance(samples, dict):
            raise TypeError(
                "LSTM prediction expects trajectory coordinates, "
                "not a dataset dict."
            )

        try:
            dense = torch.as_tensor(samples, dtype=torch.float32)
        except (TypeError, ValueError):
            dense = None

        if dense is not None and dense.dim() == 2:
            trajectories = [dense]
        elif dense is not None and dense.dim() == 3:
            trajectories = list(dense)
        elif isinstance(samples, (list, tuple)):
            trajectories = [
                torch.as_tensor(item, dtype=torch.float32)
                for item in samples
            ]
        else:
            raise TypeError(
                "Expected one [T, 2] trajectory or a collection of them."
            )

        if not trajectories:
            raise ValueError("Prediction received no trajectories.")
        for index, trajectory in enumerate(trajectories):
            if (
                trajectory.dim() != 2
                or trajectory.size(-1) != self.input_dim
            ):
                raise ValueError(
                    f"Prediction trajectory at index {index} must have shape "
                    f"[T, {self.input_dim}]."
                )

        processed_samples = []
        for sample_index, trajectory in enumerate(trajectories):
            processed = self.preprocessor.process(
                past_traj=trajectory,
                current_state=None,
                future_traj=None,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                raise ValueError(
                    f"Prediction trajectory at index {sample_index} must contain "
                    "at least two observed points."
                )
            processed_samples.append(processed)

        device = next(self.parameters()).device
        model_input = {
            key: torch.stack([processed[key] for processed in processed_samples]).to(device)
            for key in ("obs_traj", "obs_disp", "obs_mask", "last_position")
        }
        model_input["pred_len"] = self.pred_len

        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        if isinstance(output, dict):
            if "mode_means" in output:
                return self._format_gmm_prediction(output)
            return {
                "trajectories": output["pred_trajs"],
                "probabilities": output["confidences"],
                "covariances": None,
            }
        return self._format_single_mode_prediction(output)

    @staticmethod
    def _format_gmm_prediction(output):
        """Sort GMM outputs by descending mode probability.

        Args:
            output: Postprocessed GMM dictionary containing mode means,
                probabilities, and covariances.

        Returns:
            Public prediction tensors with consistently reordered modes.
        """
        trajectories = output["mode_means"]
        probabilities = output["mode_probabilities"]
        covariances = output["mode_covariances"]
        sorted_probabilities, indices = probabilities.sort(
            dim=-1,
            descending=True,
        )

        trajectory_index = indices.unsqueeze(-1).unsqueeze(-1).expand(
            *indices.shape,
            trajectories.size(-2),
            trajectories.size(-1),
        )
        covariance_index = (
            indices.unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(
                *indices.shape,
                covariances.size(-3),
                covariances.size(-2),
                covariances.size(-1),
            )
        )
        return {
            "trajectories": trajectories.gather(
                dim=-3,
                index=trajectory_index,
            ),
            "probabilities": sorted_probabilities,
            "covariances": covariances.gather(
                dim=-4,
                index=covariance_index,
            ),
        }

    @staticmethod
    def _format_single_mode_prediction(output):
        """Format point or Gaussian output channels for public inference.

        Gaussian heads describe displacement uncertainty at each step.
        Cumulative position covariance is therefore the running sum of the
        per-step covariance matrices.

        Args:
            output: Point or Gaussian prediction tensor ending in two, four,
                or five channels.

        Returns:
            A single-mode public prediction dictionary with optional
            cumulative position covariances.
        """
        if output.size(-1) not in {2, 4, 5}:
            raise ValueError("LSTM prediction output must end in 2, 4, or 5 channels.")

        trajectories = output[..., :2].unsqueeze(-3)
        covariances = None
        if output.size(-1) == 4:
            variance = torch.exp(output[..., 2:4].clamp(min=-20.0, max=20.0))
            covariances = torch.cumsum(
                torch.diag_embed(variance), dim=-3
            ).unsqueeze(-4)
        elif output.size(-1) == 5:
            scale_x = torch.exp(output[..., 2].clamp(min=-20.0, max=20.0))
            scale_y = torch.exp(output[..., 3].clamp(min=-20.0, max=20.0))
            correlation = torch.tanh(output[..., 4])
            step_covariance = torch.stack([
                scale_x.square(),
                correlation * scale_x * scale_y,
                correlation * scale_x * scale_y,
                scale_y.square(),
            ], dim=-1).reshape(*output.shape[:-1], 2, 2)
            covariances = torch.cumsum(step_covariance, dim=-3).unsqueeze(-4)

        return {
            "trajectories": trajectories,
            "probabilities": torch.ones(
                trajectories.shape[:-2],
                device=trajectories.device,
                dtype=trajectories.dtype,
            ),
            "covariances": covariances,
        }

    def postprocess(self, raw_output, model_input):
        """Translate displacement predictions into absolute trajectories.

        Args:
            raw_output: Tensor or prediction dictionary returned by ``forward``.
            model_input: Preprocessed input containing ``last_position``.

        Returns:
            Absolute prediction output, or ``raw_output`` when no
            postprocessor is configured.
        """
        if self.postprocessor is None:
            return raw_output
        if isinstance(raw_output, dict) and "mode_means" in raw_output:
            postprocessor_input = dict(raw_output)
            postprocessor_input["pred_trajs"] = raw_output["mode_means"]
            processed = self.postprocessor.process(
                postprocessor_input,
                model_input["last_position"],
            )
            absolute_means = processed.pop("pred_trajs")
            probabilities = raw_output["mode_probabilities"]
            top_mode = probabilities.argmax(dim=-1)
            gather_index = top_mode.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            gather_index = gather_index.expand(
                *top_mode.shape,
                1,
                absolute_means.size(-2),
                absolute_means.size(-1),
            )
            processed["pred_traj"] = absolute_means.gather(
                dim=-3,
                index=gather_index,
            ).squeeze(-3)
            processed["mode_means"] = absolute_means
            processed["mode_covariances"] = torch.cumsum(
                raw_output["mode_covariances"],
                dim=-3,
            )
            return processed
        return self.postprocessor.process(raw_output, model_input["last_position"])

    def _collect_trajectory_inputs(self, inputs):
        """Collect observation displacements and their aligned validity mask.

        Args:
            inputs: Model-input dictionary containing ``obs_disp`` with shape
                ``[N, obs_len - 1, input_dim]`` and ``obs_mask`` with shape
                ``[N, obs_len]``.

        Returns:
            A pair ``(obs_disp, obs_disp_mask)``. ``obs_disp_mask`` has shape
            ``[N, obs_len - 1]`` and marks a displacement valid only when both
            positions defining it are valid.

        Raises:
            KeyError: If a required observation field is absent.
            ValueError: If the observation tensors do not follow the model
                contract.
        """
        obs_disp = inputs["obs_disp"]
        obs_mask = inputs["obs_mask"]
        if (
            obs_disp.dim() != 3
            or obs_disp.size(-1) != self.input_dim
        ):
            raise ValueError(
                "obs_disp must have shape [N, obs_len - 1, input_dim]."
            )
        if obs_mask.dim() != 2:
            raise ValueError("obs_mask must have shape [N, obs_len].")
        if (
            obs_disp.size(0) != obs_mask.size(0)
            or obs_disp.size(1) + 1 != obs_mask.size(1)
        ):
            raise ValueError(
                "obs_disp and obs_mask must describe the same histories."
            )
        obs_disp_mask = (
            obs_mask[:, 1:].to(dtype=torch.bool)
            & obs_mask[:, :-1].to(dtype=torch.bool)
        )
        return obs_disp, obs_disp_mask

    def _encode_trajectory(self, obs_disp, obs_disp_mask):
        """Encode track-layout histories with the composed trajectory encoder.

        Args:
            obs_disp: Observation displacements with shape
                ``[N, obs_len - 1, input_dim]``.
            obs_disp_mask: Boolean displacement mask with shape
                ``[N, obs_len - 1]``.

        Returns:
            Agent embeddings with shape
            ``[N, trajectory_encoder.embedding_dim]``.
        """
        return self.trajectory_encoder(
            obs_disp.unsqueeze(0),
            obs_disp_mask.unsqueeze(0),
        ).squeeze(0)

    @abstractmethod
    def forward(self, inputs):
        """Decode predictions from preprocessed model inputs.

        Args:
            inputs: Model-input dictionary produced by ``preprocess``.

        Returns:
            Decoder-specific raw trajectory predictions.
        """
        raise NotImplementedError


class AutoregressiveLSTMModel(_BaseTrajectoryLSTM):
    """LSTM encoder with a recurrent displacement decoder.

    At every future step, the decoder predicts a displacement and feeds that
    displacement into the next step. Decoding uses no teacher forcing.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers,
        dropout,
        preprocessor,
        postprocessor,
    ):
        """Initialize the composed encoder and autoregressive decoder.

        Args:
            prediction_head: Converts each decoder state into one displacement
                distribution or point.
            trajectory_encoder: Registered history encoder component.
            obs_len: Number of observed trajectory positions.
            pred_len: Number of future positions to predict.
            input_dim: Number of displacement features per timestep.
            embedding_dim: Decoder input-projection dimension.
            hidden_dim: Recurrent decoder hidden-state dimension.
            num_layers: Number of stacked decoder LSTM layers.
            dropout: Decoder recurrent dropout probability.
            preprocessor: Track trajectory preprocessor.
            postprocessor: Displacement-to-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            obs_len=obs_len,
            pred_len=pred_len,
            input_dim=input_dim,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()

        self.decoder = AutoregressiveLSTMDecoder(
            input_dim=self.input_dim,
            input_embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            embed_input=True,
        )
        self.state_initializer = nn.Linear(
            int(self.trajectory_encoder.embedding_dim),
            2 * self.num_layers * self.hidden_dim,
        )

    def _validate_parameters(self):
        """Validate autoregressive decoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def _initialize_decoder_state(self, trajectory_embedding):
        """Project trajectory embeddings into decoder hidden and cell states.

        Args:
            trajectory_embedding: Encoded histories with shape
                ``[N, trajectory_encoder.embedding_dim]``.

        Returns:
            A ``(hidden, cell)`` pair, each shaped
            ``[num_layers, N, hidden_dim]``.
        """
        state = self.state_initializer(trajectory_embedding).view(
            trajectory_embedding.size(0),
            2,
            self.num_layers,
            self.hidden_dim,
        )
        hidden = state[:, 0].permute(1, 0, 2).contiguous()
        cell = state[:, 1].permute(1, 0, 2).contiguous()
        return hidden, cell

    def forward(self, inputs):
        """Recurrently decode all future displacements.

        Args:
            inputs: Model-input dictionary containing observations and horizon.

        Returns:
            Prediction tensor shaped ``[N, pred_len, output_dim]``.
        """
        if not isinstance(inputs, dict):
            raise TypeError(
                "AutoregressiveLSTMModel.forward expects an input dictionary."
            )
        obs_input, obs_input_mask = self._collect_trajectory_inputs(inputs)
        pred_len = inputs.get("pred_len")
        if pred_len is None:
            raise ValueError("Model input is missing pred_len.")
        pred_len = int(pred_len)

        trajectory_embedding = self._encode_trajectory(
            obs_input,
            obs_input_mask,
        )
        hidden, cell = self._initialize_decoder_state(
            trajectory_embedding
        )
        return self.decoder(
            initial_input=obs_input[:, -1, :],
            initial_hidden=hidden,
            initial_cell=cell,
            pred_len=pred_len,
            prediction_head=self.prediction_head,
        )


class DirectLSTMModel(_BaseTrajectoryLSTM):
    """LSTM encoder with a direct multimodal trajectory decoder.

    Per-step heads receive decoder features for every mode and future step.
    Trajectory-level heads, such as the GMM head, consume the encoder state
    directly and own their mode and horizon decoding.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        hidden_dim,
        dropout,
        num_modes,
        decoder_hidden_dim,
        decoder_num_layers,
        preprocessor,
        postprocessor,
    ):
        """Initialize the composed encoder and direct decoder.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Registered history encoder component.
            obs_len: Number of observed trajectory positions.
            pred_len: Number of future positions to predict.
            input_dim: Number of displacement features per timestep.
            hidden_dim: Decoder feature dimension supplied to the head.
            dropout: Hidden-layer decoder dropout probability.
            num_modes: Number of trajectory hypotheses for per-step heads.
            decoder_hidden_dim: Hidden dimension of the decoder MLPs.
            decoder_num_layers: Number of linear layers in the decoder MLPs.
            preprocessor: Track trajectory preprocessor.
            postprocessor: Displacement-to-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            obs_len=obs_len,
            pred_len=pred_len,
            input_dim=input_dim,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.requested_num_modes = int(num_modes)
        self.trajectory_level_head = bool(
            getattr(self.prediction_head, "trajectory_level", False)
        )
        self.single_mode_head = bool(
            getattr(self.prediction_head, "requires_single_mode", False)
        )
        effective_num_modes = (
            self.prediction_head.num_modes
            if self.trajectory_level_head
            else self.requested_num_modes
        )
        self.num_modes = int(effective_num_modes)
        self._validate_parameters()
        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.encoder_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )

        if self.trajectory_level_head:
            self.direct_decoder = None
            self.confidence_head = None
            return

        self.direct_decoder = DirectMLPDecoder(
            input_dim=self.hidden_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=self.num_modes,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )
        self.confidence_head = (
            _make_mlp(
                input_dim=self.hidden_dim,
                output_dim=self.num_modes,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )
            if self.num_modes > 1
            else None
        )

    def _validate_parameters(self):
        """Validate configured direct-decoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.single_mode_head and self.requested_num_modes != 1:
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")

    def forward(self, inputs):
        """Decode the complete configured prediction horizon directly.

        Args:
            inputs: Model-input dictionary containing observations and horizon.

        Returns:
            A trajectory-level head dictionary, or a dictionary containing
            multimodal trajectories, confidence logits, and probabilities.
        """
        if not isinstance(inputs, dict):
            raise TypeError(
                "DirectLSTMModel.forward expects an input dictionary."
            )
        obs_input, obs_input_mask = self._collect_trajectory_inputs(inputs)
        pred_len = inputs.get("pred_len")
        if pred_len is None:
            raise ValueError("Model input is missing pred_len.")
        pred_len = int(pred_len)

        if pred_len != self.pred_len:
            raise ValueError("DirectLSTMModel pred_len must match its configured horizon.")

        latent = self.encoder_projection(
            self._encode_trajectory(obs_input, obs_input_mask)
        )
        if self.trajectory_level_head:
            return self.prediction_head(latent)

        features = self.direct_decoder(latent)
        pred_trajs = self.prediction_head(features)
        if self.num_modes == 1:
            return pred_trajs.squeeze(-3)

        conf_logits = self.confidence_head(latent)
        return {
            "pred_trajs": pred_trajs,
            "conf_logits": conf_logits,
            "confidences": torch.softmax(conf_logits, dim=-1),
        }
