#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from models.base_model import BaseModel


class LSTMModel(BaseModel):
    """
    Single-agent LSTM baseline that consumes only target-agent motion history.

    The model encodes the observed motion with an LSTM and decodes a future
    trajectory through a prediction head (autoregressive or direct). It expects
    track-layout batches (agents flattened into independent tracks) and uses the
    displacement preprocessor to build model-ready tensors. Predictions are
    produced in the same order as the objects in the batch.

    Construction:
        prediction_head (nn.Module): The output head. Required. May expose an
            `output_dim` attribute.
        obs_len (int): Observation length (required).
        pred_len (int): Prediction length (required).
        input_dim (int): Dimension of each input step (default 2).
        embedding_dim (int): Input embedding size.
        hidden_dim (int): LSTM hidden size.
        num_layers (int): Number of LSTM layers.
        dropout (float): Dropout between LSTM layers (applied only if
            num_layers > 1).
        head_mode (str): "autoregressive" (decode step by step) or "direct"
            (decode from the final hidden state). Validated by the component spec.
        preprocessor (object or None): Displacement preprocessor.
        postprocessor (object or None): Absolute postprocessor.
    """

    def __init__(
        self,
        prediction_head,
        obs_len,
        pred_len,
        input_dim=2,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        head_mode="autoregressive",
        preprocessor=None,
        postprocessor=None,
    ):
        """
        Initialize the LSTM model. See the class docstring for argument meanings.

        Args:
            obs_len (int): Observation length (required).
            pred_len (int): Prediction length (required).

        Raises:
            ValueError: If prediction_head is None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)

        if prediction_head is None:
            raise ValueError("LSTMModel requires a prediction_head.")

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.head_mode = head_mode
        self.prediction_head = prediction_head
        self.output_dim = getattr(prediction_head, "output_dim", None)

        self.input_embedding = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.ReLU(),
        )

        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

    def preprocess(self, batch):
        """
        Arrange a track-layout loader batch into model-ready tensors.

        Each object's trajectory is transformed by the displacement preprocessor.
        Objects with use_as_past=False or unusable trajectories are skipped for
        model input; their original positions are stored so predict(...) can
        restore outputs to batch order.

        Args:
            batch (dict): A track-layout loader batch with an "objects" list.

        Returns:
            dict: A model batch with "input" and "metadata" entries.

        Raises:
            ValueError: If no preprocessor is set or the batch is not track layout.
            TypeError: If the batch is not a dict.
        """
        if self.preprocessor is None:
            raise ValueError("LSTMModel requires a trajectory preprocessor.")
        if not isinstance(batch, dict):
            raise TypeError("LSTMModel.preprocess expects a track-loader batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("LSTMModel expects batches from the track dataloader.")

        objects = batch.get("objects", [])
        obs_len = self.obs_len
        pred_len = self.pred_len
        coord_dim = self.input_dim

        obs_traj, obs_disp, obs_mask = [], [], []
        last_position = []
        target_agent, use_as_context = [], []
        track_ids, class_names = [], []
        selected_indices = []

        for object_index, obj in enumerate(objects):
            if not bool(obj.get("use_as_past", True)):
                continue

            processed = self.preprocessor.process(
                obj.get("past_traj", []),
                obj.get("current_state", {}),
                obj.get("future_traj", []),
                obs_len,
                pred_len,
            )
            if processed is None:
                continue

            obs_traj.append(processed["obs_traj"])
            obs_disp.append(processed["obs_disp"])
            obs_mask.append(processed["obs_mask"])
            last_position.append(processed["last_position"])

            target_agent.append(bool(obj.get("target_agent", True)))
            use_as_context.append(bool(obj.get("use_as_context", True)))
            track_ids.append(obj.get("track_id"))
            class_names.append(obj.get("agent_class"))
            selected_indices.append(object_index)

        input_dict = {
            "obs_traj": self._stack_or_empty(obs_traj, obs_len, coord_dim),
            "obs_disp": self._stack_or_empty(obs_disp, obs_len - 1, coord_dim),
            "obs_mask": self._stack_or_empty(obs_mask, obs_len, dtype=torch.bool),
            "last_position": self._stack_or_empty(last_position, coord_dim),
            "target_agent": torch.tensor(target_agent, dtype=torch.bool),
            "use_as_context": torch.tensor(use_as_context, dtype=torch.bool),
            "pred_len": pred_len,
        }

        model_batch = dict(batch)
        model_batch["input"] = input_dict
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "ego_states": batch.get("ego_states", []),
            "track_ids": track_ids,
            "class_names": class_names,
            "selected_indices": selected_indices,
            "num_objects": len(objects),
        }
        return model_batch

    def predict(self, batch):
        model_batch = self.preprocess(batch)
        raw_output = self.forward(model_batch["input"])
        final_output = self.postprocess(raw_output, model_batch["input"])
        return (
            self._restore_batch_order(raw_output, model_batch),
            self._restore_batch_order(final_output, model_batch),
        )

    def forward(self, obs_traj, pred_len=None):
        """
        Encode the observation and decode a future trajectory (raw output).

        Args:
            obs_traj (torch.Tensor or dict): Observation displacements
                [num_tracks, obs_len - 1, 2], or the model input dict (from which
                obs_disp and pred_len are read).
            pred_len (int or None): Prediction length; required if not provided
                via the input dict.

        Returns:
            torch.Tensor or dict: The raw head output.

        Raises:
            ValueError: If pred_len is not available.
        """
        if isinstance(obs_traj, dict):
            obs_traj, pred_len = self._read_inputs(obs_traj)

        if pred_len is None:
            raise ValueError("pred_len must be provided or included in model inputs.")

        decoder_input = obs_traj[:, -1, :]
        hidden, cell = self._encode(obs_traj)
        return self._decode(decoder_input, hidden, cell, pred_len)

    def postprocess(self, raw_output, model_input):
        """
        Convert raw output into absolute trajectories via the postprocessor.

        Args:
            raw_output (torch.Tensor or dict): The raw head output.
            model_input (dict): The model input dict; must contain
                "last_position".

        Returns:
            torch.Tensor or dict: The absolute trajectory prediction, or the raw
                output unchanged if no postprocessor is set.

        Raises:
            ValueError: If a postprocessor is set but last_position is missing.
        """
        if self.postprocessor is None:
            return raw_output
        if not isinstance(model_input, dict) or "last_position" not in model_input:
            raise ValueError("LSTMModel.postprocess requires input['last_position'].")
        return self.postprocessor.process(raw_output, model_input["last_position"])

    def _encode(self, obs_traj):
        """
        Embed and encode the observation with the LSTM.

        Args:
            obs_traj (torch.Tensor): Observation input [num_tracks, T, input_dim].

        Returns:
            tuple: (hidden, cell) LSTM states.
        """
        embedded = self.input_embedding(obs_traj)
        _, (hidden, cell) = self.encoder(embedded)
        return hidden, cell

    def _decode(self, decoder_input, hidden, cell, pred_len):
        """
        Decode a future trajectory through the prediction head.

        Args:
            decoder_input (torch.Tensor): Last observed step [num_tracks, input_dim].
            hidden (torch.Tensor): LSTM hidden state.
            cell (torch.Tensor): LSTM cell state.
            pred_len (int): Prediction length.

        Returns:
            torch.Tensor or dict: The head output.
        """
        if self.head_mode == "direct":
            return self.prediction_head(hidden[-1])
        return self.prediction_head(decoder_input, hidden, cell, pred_len)

    @staticmethod
    def _read_inputs(inputs):
        """
        Extract the encoder input (displacements) and pred_len from an input dict.

        Args:
            inputs (dict): The model input dict.

        Returns:
            tuple: (obs_input, pred_len). Prefers obs_disp; falls back to obs_traj.
        """
        obs_input = inputs.get("obs_disp")
        if obs_input is None:
            obs_input = inputs["obs_traj"]
        return obs_input, inputs.get("pred_len")

    @staticmethod
    def _stack_or_empty(values, *shape, dtype=torch.float32):
        """
        Stack a list of tensors, or return an empty tensor of the given trailing
        shape when the list is empty.

        Args:
            values (list[torch.Tensor]): Per-object tensors to stack.
            *shape: Trailing shape used for the empty case.
            dtype (torch.dtype): Dtype for the empty case.

        Returns:
            torch.Tensor: The stacked tensor, or an empty [0, *shape] tensor.
        """
        if values:
            return torch.stack(values)
        return torch.empty(0, *shape, dtype=dtype)

    def _restore_batch_order(self, output, model_batch):
        metadata = model_batch.get("metadata", {})
        selected_indices = metadata.get("selected_indices", [])
        num_objects = int(metadata.get("num_objects", len(selected_indices)))

        if isinstance(output, dict):
            restored = dict(output)
            if "pred_trajs" in restored:
                restored["pred_trajs"] = self._restore_tensor_order(
                    restored["pred_trajs"],
                    selected_indices,
                    num_objects,
                )
            return restored

        if isinstance(output, torch.Tensor):
            return self._restore_tensor_order(output, selected_indices, num_objects)

        return output

    @staticmethod
    def _restore_tensor_order(tensor, selected_indices, num_objects):
        if tensor.size(0) != len(selected_indices):
            raise ValueError("Prediction count does not match selected_indices.")

        shape = (num_objects,) + tuple(tensor.shape[1:])
        restored = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
        if selected_indices:
            index = torch.tensor(selected_indices, dtype=torch.long, device=tensor.device)
            restored[index] = tensor
        return restored
