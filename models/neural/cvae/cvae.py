#!/usr/bin/env python3

from abc import abstractmethod

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from models.base_model import BaseModel
from models.components.trajectory import (
    AutoregressiveLSTMDecoder,
    DirectMLPDecoder,
)


class _BaseCVAE(BaseModel):
    """Shared track-level conditional variational trajectory predictor.

    The model encodes observed displacements into a motion condition. During
    training, a second encoder combines the condition with the ground-truth
    future to parameterize the posterior ``q(z | past, future)``. A learned
    prior ``p(z | past)`` is matched to that posterior by KL divergence.
    Concrete subclasses decode the condition and sampled latent either in one
    direct pass or recurrently.

    Public inference uses only the learned prior. It returns ``num_modes``
    trajectory hypotheses: the prior mean and, when more modes are requested,
    independent prior samples. Point, diagonal-Gaussian, and bivariate-Gaussian
    heads share this same latent sampling path.

    Input follows the track layout. ``preprocess`` produces aligned tensors and
    masks, ``forward`` produces reconstruction and latent-distribution outputs,
    ``postprocess`` reconstructs absolute coordinates, and ``predict`` exposes
    the standard trajectory/probability/covariance dictionary.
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
        """Initialize the composed past encoder and CVAE latent modules.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Encodes masked observed displacements into one
                feature per track.
            obs_len: Number of observed trajectory positions.
            pred_len: Number of future positions to predict.
            input_dim: Coordinate or displacement feature dimension.
            embedding_dim: Input-embedding dimension.
            hidden_dim: LSTM hidden-state dimension.
            num_layers: Number of stacked LSTM layers.
            dropout: LSTM and decoder hidden-layer dropout probability.
            latent_dim: Dimension of the conditional latent variable.
            num_modes: Number of prior samples returned during inference.
            min_latent_log_variance: Lower clamp for latent log-variance.
            max_latent_log_variance: Upper clamp for latent log-variance.
            preprocessor: Converts raw trajectories into displacement tensors.
            postprocessor: Converts predicted displacements to trajectories.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.output_dim = (
            None if prediction_head is None else prediction_head.output_dim
        )

        self.latent_dim = int(latent_dim)
        self.num_modes = int(num_modes)
        self.min_latent_log_variance = float(min_latent_log_variance)
        self.max_latent_log_variance = float(max_latent_log_variance)
        _BaseCVAE._validate_parameters(self)

        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.motion_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )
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

    def _validate_parameters(self):
        """Validate configured CVAE parameters.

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
                "trajectory_encoder.obs_len must equal model obs_len - 1."
            )
        if self.latent_dim < 1 or self.num_modes < 1:
            raise ValueError("latent_dim and num_modes must be positive.")

    def preprocess(self, batch):
        """Convert a raw track-layout batch into CVAE tensors.

        Args:
            batch: Track-layout dictionary containing an ``objects`` list and
                optional identifiers.

        Returns:
            A copy of ``batch`` containing model ``input``, training ``output``,
            and alignment ``metadata`` dictionaries.
        """
        def stack_or_empty(values, *shape, dtype=torch.float32):
            """Stack tensors or create an empty tensor with known dimensions.

            Args:
                values: Tensor sequence to stack.
                *shape: Trailing dimensions for the empty fallback.
                dtype: Data type of the empty fallback.

            Returns:
                The stacked tensor or an empty ``[0, *shape]`` tensor.
            """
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
        """Preprocess usable objects into aligned per-agent records.

        Args:
            objects: Raw object dictionaries from a track-layout batch.

        Returns:
            Parallel trajectory columns, flags, identifiers, class names, and
            selected source indices for every retained object.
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

    def _encode_sequence(self, sequence, mask, embedding, encoder):
        """Encode a masked sequence and return its final hidden feature.

        Valid steps are compacted before packing, so both left-padded observed
        histories and right-padded futures are handled correctly.

        Args:
            sequence: Input tensor shaped ``[B, T, input_dim]``.
            mask: Boolean validity tensor shaped ``[B, T]``, or ``None`` when
                every step is valid.
            embedding: Module that embeds each input step.
            encoder: LSTM that encodes the packed embedded sequence.

        Returns:
            Final-layer hidden features shaped ``[B, hidden_dim]``. Rows with
            no valid steps are zero.
        """
        if sequence.dim() != 3 or sequence.size(-1) != self.input_dim:
            raise ValueError(
                f"CVAE sequence must have shape [B, T, {self.input_dim}]."
            )
        if mask is None:
            mask = torch.ones(
                sequence.shape[:2],
                dtype=torch.bool,
                device=sequence.device,
            )
        else:
            mask = mask.to(device=sequence.device, dtype=torch.bool)
        if mask.shape != sequence.shape[:2]:
            raise ValueError("CVAE sequence mask must match sequence[:2].")

        lengths = mask.sum(dim=-1)
        valid_rows = lengths > 0
        features = sequence.new_zeros(sequence.size(0), self.hidden_dim)
        if not valid_rows.any():
            return features

        valid_indices = valid_rows.nonzero(as_tuple=False).squeeze(-1)
        valid_sequence = sequence[valid_indices]
        valid_mask = mask[valid_indices]
        valid_lengths = lengths[valid_indices]
        compact = sequence.new_zeros(
            valid_sequence.size(0),
            sequence.size(1),
            sequence.size(2),
        )
        for row_index in range(valid_sequence.size(0)):
            row_values = valid_sequence[row_index][valid_mask[row_index]]
            compact[row_index, : row_values.size(0)] = row_values

        embedded = embedding(compact)
        packed = pack_padded_sequence(
            embedded,
            valid_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = encoder(packed)
        return features.index_copy(0, valid_indices, hidden[-1])

    def _encode_motion(self, obs_input, obs_mask=None):
        """Encode observed motion into the CVAE conditioning feature.

        Args:
            obs_input: Observed displacements shaped
                ``[B, obs_len - 1, input_dim]``.
            obs_mask: Boolean validity mask for the displacement steps shaped
                ``[B, obs_len - 1]``, or ``None`` when all steps are valid.

        Returns:
            Motion-conditioning features shaped ``[B, hidden_dim]``.
        """
        if obs_mask is None:
            obs_mask = torch.ones(
                obs_input.shape[:2],
                dtype=torch.bool,
                device=obs_input.device,
            )
        encoded = self.trajectory_encoder(
            obs_input.unsqueeze(0),
            obs_mask.unsqueeze(0),
        ).squeeze(0)
        return self.motion_projection(encoded)

    def _project_latent_distribution(self, projection, features):
        """Project features into diagonal-Gaussian latent parameters.

        Args:
            projection: Linear projection producing mean and log-variance.
            features: Conditioning features for the distribution.

        Returns:
            A ``(mean, log_variance)`` tuple with the configured variance clamp.
        """
        mean, log_variance = projection(features).chunk(2, dim=-1)
        return mean, log_variance.clamp(
            self.min_latent_log_variance,
            self.max_latent_log_variance,
        )

    @staticmethod
    def _sample_latent(mean, log_variance):
        """Sample a diagonal Gaussian with the reparameterization trick.

        Args:
            mean: Gaussian mean tensor.
            log_variance: Gaussian log-variance tensor matching ``mean``.

        Returns:
            A differentiable latent sample matching ``mean`` in shape.
        """
        return mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)

    def _compute_latent_distributions(
        self,
        condition,
        future_disp=None,
        future_mask=None,
    ):
        """Compute the conditional prior and optional training posterior.

        Args:
            condition: Encoded past motion shaped ``[B, hidden_dim]``.
            future_disp: Optional future displacements shaped
                ``[B, pred_len, input_dim]``.
            future_mask: Optional Boolean future validity mask shaped
                ``[B, pred_len]``.

        Returns:
            ``(prior_mean, prior_log_variance, posterior_mean,
            posterior_log_variance)``. Posterior values are ``None`` when no
            future is supplied.
        """
        prior_mean, prior_log_variance = self._project_latent_distribution(
            self.prior_projection, condition
        )
        if future_disp is None:
            return prior_mean, prior_log_variance, None, None
        future_feature = self._encode_sequence(
            future_disp,
            future_mask,
            self.future_embedding,
            self.future_encoder,
        )
        posterior_mean, posterior_log_variance = (
            self._project_latent_distribution(
            self.posterior_projection,
                torch.cat([condition, future_feature], dim=-1),
            )
        )
        return (
            prior_mean,
            prior_log_variance,
            posterior_mean,
            posterior_log_variance,
        )

    def forward(self, inputs):
        """Reconstruct a future and return its latent distributions.

        Training samples from the posterior. Evaluation with a supplied future
        uses the posterior mean for deterministic ELBO validation; calls
        without a future use the prior mean.

        Args:
            inputs: Model-input dictionary containing observed displacement or
                trajectory tensors, masks, ``pred_len``, and optionally future
                displacements and their mask.

        Returns:
            A dictionary with ``reconstruction`` and ``latent`` entries.
        """
        if not isinstance(inputs, dict):
            raise TypeError("CVAE.forward expects an input dictionary.")
        obs_input = inputs.get("obs_disp")
        obs_step_mask = None
        if obs_input is None:
            obs_input = inputs["obs_traj"]
            obs_step_mask = inputs.get("obs_mask")
        elif inputs.get("obs_mask") is not None:
            obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
            obs_step_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        pred_len = inputs.get("pred_len")
        if pred_len is None:
            raise ValueError("Model input is missing pred_len.")
        pred_len = int(pred_len)

        if pred_len != self.pred_len:
            raise ValueError("CVAE pred_len must match its configured horizon.")
        condition = self._encode_motion(obs_input, obs_step_mask)
        latent = self._compute_latent_distributions(
            condition,
            inputs.get("future_disp"),
            inputs.get("future_mask"),
        )
        prior_mean, prior_log_variance, posterior_mean, posterior_log_variance = latent
        if posterior_mean is None:
            z = prior_mean
        elif self.training:
            z = self._sample_latent(
                posterior_mean,
                posterior_log_variance,
            )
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
        """Predict multimodal futures from raw observed trajectories.

        Args:
            samples: One ``[T, input_dim]`` trajectory, a dense trajectory
                batch, or a collection of variable-length trajectories.

        Returns:
            A dictionary containing absolute trajectories shaped
            ``[B, K, pred_len, 2]``, uniform mode probabilities, and optional
            covariance matrices.
        """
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
        obs_mask = torch.stack(
            [sample["obs_mask"] for sample in processed_samples]
        ).to(device)
        obs_step_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        condition = self._encode_motion(obs_input, obs_step_mask)
        prior_mean, prior_log_variance, _, _ = (
            self._compute_latent_distributions(condition)
        )

        batch_size = condition.size(0)
        means = prior_mean.unsqueeze(1)
        if self.num_modes > 1:
            sampled = self._sample_latent(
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
        return self._format_prediction(raw, last_position)

    def postprocess(self, raw_output, model_input):
        """Convert reconstructed displacements into absolute trajectories.

        Args:
            raw_output: CVAE forward dictionary or reconstruction tensor.
            model_input: Input dictionary containing ``last_position``.

        Returns:
            The reconstruction with its first two channels converted to
            absolute coordinates.
        """
        reconstruction = (
            raw_output["reconstruction"]
            if isinstance(raw_output, dict)
            else raw_output
        )
        return self.postprocessor.process(
            reconstruction, model_input["last_position"]
        )

    def _format_prediction(self, raw, last_position):
        """Format decoded modes into the public prediction dictionary.

        Args:
            raw: Head outputs shaped ``[B, K, pred_len, output_dim]``.
            last_position: Last observed absolute positions shaped
                ``[B, input_dim]``.

        Returns:
            Absolute trajectories, uniform probabilities, and optional
            accumulated position covariance matrices.
        """
        absolute = self.postprocessor.process(raw, last_position)
        probabilities = torch.full(
            raw.shape[:2],
            1.0 / raw.size(1),
            device=raw.device,
            dtype=raw.dtype,
        )
        return {
            "trajectories": absolute[..., :2],
            "probabilities": probabilities,
            "covariances": self._position_covariances(raw),
        }

    @staticmethod
    def _position_covariances(raw):
        """Convert head uncertainty channels to position covariances.

        Args:
            raw: Point, diagonal-Gaussian, or bivariate-Gaussian displacement
                outputs shaped ``[..., pred_len, output_dim]``.

        Returns:
            Accumulated covariance matrices shaped
            ``[..., pred_len, 2, 2]``, or ``None`` for point outputs.
        """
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
        """Decode one future from a motion condition and latent value.

        Args:
            condition: Encoded motion features shaped ``[B, hidden_dim]``.
            latent: Latent values shaped ``[B, latent_dim]``.
            pred_len: Number of future steps to decode.
            last_displacement: Last observed displacement shaped
                ``[B, input_dim]``.

        Returns:
            Head outputs shaped ``[B, pred_len, output_dim]``.
        """
        raise NotImplementedError


class DirectCVAE(_BaseCVAE):
    """Conditional VAE that decodes the complete future in one MLP pass."""

    def __init__(
        self,
        *args,
        decoder_hidden_dim,
        decoder_num_layers,
        **kwargs,
    ):
        """Initialize the direct trajectory decoder.

        Args:
            *args: Positional arguments forwarded to ``_BaseCVAE``.
            decoder_hidden_dim: Hidden dimension of the decoder MLP.
            decoder_num_layers: Number of decoder MLP linear layers.
            **kwargs: Keyword arguments forwarded to ``_BaseCVAE``.

        Returns:
            None.
        """
        super().__init__(*args, **kwargs)
        self.decoder = DirectMLPDecoder(
            input_dim=self.hidden_dim + self.latent_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=1,
            hidden_dim=decoder_hidden_dim or self.hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        """Decode all future steps simultaneously.

        Args:
            condition: Encoded motion features shaped ``[B, hidden_dim]``.
            latent: Latent values shaped ``[B, latent_dim]``.
            pred_len: Number of future steps to decode.
            last_displacement: Unused last observed displacement.

        Returns:
            Head outputs shaped ``[B, pred_len, output_dim]``.
        """
        del last_displacement
        features = self.decoder(
            torch.cat([condition, latent], dim=-1)
        ).squeeze(-3)
        return self.prediction_head(features)


class AutoregressiveCVAE(_BaseCVAE):
    """Conditional VAE that recurrently decodes future displacements."""

    def __init__(self, *args, **kwargs):
        """Initialize the recurrent trajectory decoder.

        Args:
            *args: Positional arguments forwarded to ``_BaseCVAE``.
            **kwargs: Keyword arguments forwarded to ``_BaseCVAE``.

        Returns:
            None.
        """
        super().__init__(*args, **kwargs)
        decoder_state_dim = self.num_layers * self.hidden_dim
        self.hidden_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.cell_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.decoder = AutoregressiveLSTMDecoder(
            input_dim=self.input_dim,
            input_embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            embed_input=True,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        """Decode future steps autoregressively.

        Args:
            condition: Encoded motion features shaped ``[B, hidden_dim]``.
            latent: Latent values shaped ``[B, latent_dim]``.
            pred_len: Number of future steps to decode.
            last_displacement: Initial decoder input shaped
                ``[B, input_dim]``.

        Returns:
            Head outputs shaped ``[B, pred_len, output_dim]``.
        """
        combined = torch.cat([condition, latent], dim=-1)
        batch_size = combined.size(0)
        hidden = self.hidden_projection(combined).view(
            batch_size, self.num_layers, self.hidden_dim
        ).transpose(0, 1).contiguous()
        cell = self.cell_projection(combined).view(
            batch_size, self.num_layers, self.hidden_dim
        ).transpose(0, 1).contiguous()
        return self.decoder(
            initial_input=last_displacement,
            initial_hidden=hidden,
            initial_cell=cell,
            pred_len=pred_len,
            prediction_head=self.prediction_head,
        )
