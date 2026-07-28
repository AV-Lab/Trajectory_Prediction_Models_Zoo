#!/usr/bin/env python3

from abc import abstractmethod

import torch
import torch.nn as nn

from models.base_model import BaseModel


def _make_mlp(
    input_dim,
    output_dim,
    hidden_dim,
    num_layers,
    dropout,
):
    """Build a ReLU MLP for the direct CVAE decoder."""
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


class BaseCVAE(BaseModel):
    """Shared conditional latent-variable encoder and prediction contract."""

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
        obs_len,
        pred_len,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers,
        dropout,
        latent_dim,
        num_modes,
        min_latent_log_variance,
        max_latent_log_variance,
        preprocessor,
        postprocessor,
    ):
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        if prediction_head is None:
            raise ValueError(f"{type(self).__name__} requires a prediction_head.")

        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.prediction_head = prediction_head
        self.output_dim = prediction_head.output_dim

        self.input_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.encoder = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

        self.latent_dim = int(latent_dim)
        self.num_modes = int(num_modes)
        self.min_latent_log_variance = float(min_latent_log_variance)
        self.max_latent_log_variance = float(max_latent_log_variance)
        if self.latent_dim < 1 or self.num_modes < 1:
            raise ValueError("latent_dim and num_modes must be positive.")

        self.future_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.future_encoder = nn.LSTM(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.prior_projection = nn.Linear(self.hidden_dim, 2 * self.latent_dim)
        self.posterior_projection = nn.Linear(
            2 * self.hidden_dim, 2 * self.latent_dim
        )

    def preprocess(self, batch):
        """Convert a track-layout batch into CVAE inputs and targets."""
        def stack_or_empty(values, *shape, dtype=torch.float32):
            if values:
                return torch.stack(values)
            return torch.empty(0, *shape, dtype=dtype)

        if self.preprocessor is None:
            raise ValueError(
                f"{type(self).__name__} requires a trajectory preprocessor."
            )
        if not isinstance(batch, dict):
            raise TypeError(
                f"{type(self).__name__}.preprocess expects a batch dict."
            )
        if batch.get("layout") != "track":
            raise ValueError(
                f"{type(self).__name__} expects the track dataloader layout."
            )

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
            "future_disp": future_disp,
            "future_mask": future_mask,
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
        """Preprocess usable objects into aligned CVAE record columns."""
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

    def _encode(self, obs_input):
        """Encode observed displacements into LSTM hidden and cell states."""
        embedded = self.input_embedding(obs_input)
        _, state = self.encoder(embedded)
        return state

    def _distribution(self, projection, features):
        mean, log_variance = projection(features).chunk(2, dim=-1)
        return mean, log_variance.clamp(
            self.min_latent_log_variance,
            self.max_latent_log_variance,
        )

    @staticmethod
    def _sample(mean, log_variance):
        return mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)

    def _encode_condition(self, obs_input):
        hidden, _ = self._encode(obs_input)
        return hidden[-1]

    def _latent_parameters(self, condition, future_disp=None):
        prior_mean, prior_log_variance = self._distribution(
            self.prior_projection, condition
        )
        if future_disp is None:
            return prior_mean, prior_log_variance, None, None
        embedded = self.future_embedding(future_disp)
        _, (future_hidden, _) = self.future_encoder(embedded)
        posterior_mean, posterior_log_variance = self._distribution(
            self.posterior_projection,
            torch.cat([condition, future_hidden[-1]], dim=-1),
        )
        return (
            prior_mean,
            prior_log_variance,
            posterior_mean,
            posterior_log_variance,
        )

    def forward(self, inputs):
        if not isinstance(inputs, dict):
            raise TypeError("CVAE.forward expects an input dictionary.")
        obs_input = inputs.get("obs_disp")
        if obs_input is None:
            obs_input = inputs["obs_traj"]
        pred_len = inputs.get("pred_len")
        if pred_len is None:
            raise ValueError("Model input is missing pred_len.")
        pred_len = int(pred_len)

        if pred_len != self.pred_len:
            raise ValueError("CVAE pred_len must match its configured horizon.")
        condition = self._encode_condition(obs_input)
        latent = self._latent_parameters(condition, inputs.get("future_disp"))
        prior_mean, prior_log_variance, posterior_mean, posterior_log_variance = latent
        if posterior_mean is None:
            z = prior_mean
        elif self.training:
            z = self._sample(posterior_mean, posterior_log_variance)
        else:
            z = posterior_mean
        reconstruction = self._decode(
            condition, z, pred_len, obs_input[:, -1, :]
        )
        return {
            "reconstruction": reconstruction,
            "latent": {
                "prior_mean": prior_mean,
                "prior_log_variance": prior_log_variance,
                "posterior_mean": posterior_mean,
                "posterior_log_variance": posterior_log_variance,
            },
        }

    @torch.no_grad()
    def predict(self, samples):
        if isinstance(samples, dict):
            raise TypeError(
                "CVAE prediction expects trajectory coordinates, "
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
        for index, trajectory in enumerate(trajectories):
            processed = self.preprocessor.process(
                past_traj=trajectory,
                current_state=None,
                future_traj=None,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                raise ValueError(
                    f"Prediction trajectory at index {index} needs at least two points."
                )
            processed_samples.append(processed)

        device = next(self.parameters()).device
        obs_input = torch.stack(
            [sample["obs_disp"] for sample in processed_samples]
        ).to(device)
        last_position = torch.stack(
            [sample["last_position"] for sample in processed_samples]
        ).to(device)
        condition = self._encode_condition(obs_input)
        prior_mean, prior_log_variance, _, _ = self._latent_parameters(condition)

        batch_size = condition.size(0)
        means = prior_mean.unsqueeze(1)
        if self.num_modes > 1:
            sampled = self._sample(
                prior_mean[:, None, :].expand(-1, self.num_modes - 1, -1),
                prior_log_variance[:, None, :].expand(-1, self.num_modes - 1, -1),
            )
            latents = torch.cat([means, sampled], dim=1)
        else:
            latents = means
        flat_condition = condition[:, None, :].expand(
            -1, self.num_modes, -1
        ).reshape(batch_size * self.num_modes, -1)
        flat_latents = latents.reshape(batch_size * self.num_modes, -1)
        flat_last_disp = obs_input[:, -1, :][:, None, :].expand(
            -1, self.num_modes, -1
        ).reshape(batch_size * self.num_modes, -1)
        raw = self._decode(
            flat_condition, flat_latents, self.pred_len, flat_last_disp
        ).reshape(batch_size, self.num_modes, self.pred_len, self.output_dim)
        absolute = self.postprocessor.process(raw, last_position)
        trajectories = absolute[..., :2]
        covariances = self._position_covariances(raw)
        probabilities = torch.full(
            (batch_size, self.num_modes),
            1.0 / self.num_modes,
            device=raw.device,
            dtype=raw.dtype,
        )
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": covariances,
        }

    def postprocess(self, raw_output, model_input):
        reconstruction = (
            raw_output["reconstruction"]
            if isinstance(raw_output, dict)
            else raw_output
        )
        return self.postprocessor.process(
            reconstruction, model_input["last_position"]
        )

    @staticmethod
    def _position_covariances(raw):
        if raw.size(-1) == 2:
            return None
        if raw.size(-1) == 4:
            variance = torch.exp(raw[..., 2:4].clamp(-20.0, 20.0))
            return torch.cumsum(torch.diag_embed(variance), dim=-3)
        scale_x = torch.exp(raw[..., 2].clamp(-20.0, 20.0))
        scale_y = torch.exp(raw[..., 3].clamp(-20.0, 20.0))
        rho = torch.tanh(raw[..., 4])
        covariance = torch.stack(
            [
                scale_x.square(),
                rho * scale_x * scale_y,
                rho * scale_x * scale_y,
                scale_y.square(),
            ],
            dim=-1,
        ).reshape(*raw.shape[:-1], 2, 2)
        return torch.cumsum(covariance, dim=-3)

    @abstractmethod
    def _decode(self, condition, latent, pred_len, last_displacement):
        raise NotImplementedError


class DirectCVAE(BaseCVAE):
    """CVAE with one direct decoder pass for the complete future."""

    def __init__(
        self,
        *args,
        decoder_hidden_dim,
        decoder_num_layers,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.decoder = _make_mlp(
            self.hidden_dim + self.latent_dim,
            self.pred_len * self.hidden_dim,
            hidden_dim=decoder_hidden_dim or self.hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        features = self.decoder(torch.cat([condition, latent], dim=-1))
        features = features.view(condition.size(0), pred_len, self.hidden_dim)
        return self.prediction_head(features)


class AutoregressiveCVAE(BaseCVAE):
    """CVAE with a recurrent displacement decoder."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        decoder_state_dim = self.num_layers * self.hidden_dim
        self.hidden_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.cell_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.decoder_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.LSTM(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        combined = torch.cat([condition, latent], dim=-1)
        batch_size = combined.size(0)
        hidden = self.hidden_projection(combined).view(
            batch_size, self.num_layers, self.hidden_dim
        ).transpose(0, 1).contiguous()
        cell = self.cell_projection(combined).view(
            batch_size, self.num_layers, self.hidden_dim
        ).transpose(0, 1).contiguous()
        decoder_input = last_displacement
        predictions = []
        for _ in range(pred_len):
            embedded = self.decoder_embedding(decoder_input).unsqueeze(1)
            feature, (hidden, cell) = self.decoder(embedded, (hidden, cell))
            raw = self.prediction_head(feature.squeeze(1))
            predictions.append(raw)
            decoder_input = self.prediction_head.position(raw)
        return torch.stack(predictions, dim=-2)
