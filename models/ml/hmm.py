#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import warnings

import numpy as np
import torch

from models.base_model import BaseModel


class GaussianHMMModel(BaseModel):
    """Gaussian HMM over agent-aligned two-dimensional displacements."""

    minimum_observations = 2

    def __init__(
        self,
        obs_len,
        pred_len,
        input_dim,
        num_states,
        covariance_type,
        num_initializations,
        random_seed,
        max_iterations,
        tolerance,
        min_covar,
        verbose,
        normalize_displacements,
        normalization_epsilon,
        heading_epsilon,
        probability_floor,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.num_states = int(num_states)
        self.covariance_type = str(covariance_type)
        self.num_initializations = int(num_initializations)
        self.random_seed = int(random_seed)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.min_covar = float(min_covar)
        self.verbose = bool(verbose)
        self.normalize_displacements = bool(normalize_displacements)
        self.normalization_epsilon = float(normalization_epsilon)
        self.heading_epsilon = float(heading_epsilon)
        self.probability_floor = float(probability_floor)

        self._validate_parameters()

        start = torch.full((self.num_states,), 1.0 / self.num_states)
        transition = torch.full(
            (self.num_states, self.num_states),
            1.0 / self.num_states,
        )
        means = torch.zeros(self.num_states, self.input_dim)
        covariances = torch.eye(self.input_dim).repeat(self.num_states, 1, 1)

        self.register_buffer("start_probabilities", start)
        self.register_buffer("transition_matrix", transition)
        self.register_buffer("state_means", means)
        self.register_buffer("state_covariances", covariances)
        self.register_buffer("normalization_mean", torch.zeros(self.input_dim))
        self.register_buffer("normalization_scale", torch.ones(self.input_dim))
        self.register_buffer("fitted", torch.tensor(False))
        self.register_buffer(
            "training_log_likelihood",
            torch.tensor(float("-inf")),
        )
        self.register_buffer(
            "validation_log_likelihood",
            torch.tensor(float("nan")),
        )
        self.register_buffer(
            "winning_initialization",
            torch.tensor(-1, dtype=torch.long),
        )

        self._fit_diagnostics = []

    def _validate_parameters(self):
        """Validate configured HMM parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.obs_len < self.minimum_observations:
            raise ValueError("HMM requires obs_len >= 2.")
        if self.pred_len < 1:
            raise ValueError("HMM requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("HMM currently supports 2D positions only.")
        if self.num_states < 1:
            raise ValueError("num_states must be positive.")
        if self.num_initializations < 1:
            raise ValueError("num_initializations must be positive.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive.")
        if min(
            self.tolerance,
            self.min_covar,
            self.normalization_epsilon,
            self.heading_epsilon,
            self.probability_floor,
        ) <= 0.0:
            raise ValueError("HMM numerical stability parameters must be positive.")

    def preprocess(self, batch):
        """Convert one track-layout batch into aligned training sequences."""
        if not isinstance(batch, dict):
            raise TypeError("HMM.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("HMM expects the track dataloader layout.")

        sequences = []
        track_ids = []
        for obj in batch.get("objects", []):
            if not bool(obj.get("use_as_past", True)):
                continue
            sequence = self._training_sequence(obj)
            if sequence is None:
                continue
            sequences.append(sequence)
            track_ids.append(obj.get("track_id"))

        return {
            "input": {"sequences": sequences},
            "output": {},
            "metadata": {"track_ids": track_ids},
        }

    def fit_offline(self, dataloader):
        """Fit several deterministic EM initializations and keep the best."""
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError as error:
            raise ImportError(
                "Training model/hmm requires hmmlearn. "
                "Install it with `python -m pip install hmmlearn==0.3.3`."
            ) from error

        sequences = self._collect_sequences(dataloader)
        if not sequences:
            raise RuntimeError("HMM training found no valid trajectory sequences.")

        concatenated = torch.cat(sequences).cpu().numpy().astype(np.float64)
        lengths = [int(sequence.size(0)) for sequence in sequences]
        normalized, mean, scale = self._normalize_training_data(concatenated)

        best_model = None
        best_score = float("-inf")
        best_initialization = -1
        diagnostics = []

        for initialization in range(self.num_initializations):
            seed = self.random_seed + initialization
            if self.verbose:
                print(
                    f"[hmm] initialization "
                    f"{initialization + 1}/{self.num_initializations} "
                    f"(seed={seed})",
                    flush=True,
                )
            candidate = GaussianHMM(
                n_components=self.num_states,
                covariance_type="full",
                min_covar=self.min_covar,
                random_state=seed,
                n_iter=self.max_iterations,
                tol=self.tolerance,
                verbose=self.verbose,
                algorithm="viterbi",
                implementation="log",
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    candidate.fit(normalized, lengths)
                score = float(candidate.score(normalized, lengths))
                self._validate_fitted_candidate(candidate, score)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                diagnostics.append({
                    "initialization": initialization,
                    "seed": seed,
                    "score": float("-inf"),
                    "converged": False,
                    "error": str(error),
                })
                if self.verbose:
                    print(
                        f"[hmm] initialization {initialization + 1} failed: "
                        f"{error}",
                        flush=True,
                    )
                continue

            converged = bool(candidate.monitor_.converged)
            diagnostics.append({
                "initialization": initialization,
                "seed": seed,
                "score": score,
                "converged": converged,
                "iterations": int(candidate.monitor_.iter),
            })
            if self.verbose:
                print(
                    f"[hmm] initialization {initialization + 1} finished: "
                    f"log_likelihood={score:.6f}, "
                    f"iterations={candidate.monitor_.iter}, "
                    f"converged={converged}",
                    flush=True,
                )
            if score > best_score:
                best_model = candidate
                best_score = score
                best_initialization = initialization

        if best_model is None:
            raise RuntimeError(
                "Every HMM EM initialization failed. "
                f"Diagnostics: {diagnostics}"
            )

        physical_means = best_model.means_ * scale + mean
        scale_matrix = np.diag(scale)
        physical_covariances = np.stack([
            scale_matrix @ covariance @ scale_matrix
            for covariance in best_model.covars_
        ])
        physical_covariances = self._regularize_covariances(
            physical_covariances
        )

        device = self.start_probabilities.device
        dtype = self.start_probabilities.dtype
        with torch.no_grad():
            self.start_probabilities.copy_(
                torch.as_tensor(best_model.startprob_, device=device, dtype=dtype)
            )
            self.transition_matrix.copy_(
                torch.as_tensor(best_model.transmat_, device=device, dtype=dtype)
            )
            self.state_means.copy_(
                torch.as_tensor(physical_means, device=device, dtype=dtype)
            )
            self.state_covariances.copy_(
                torch.as_tensor(
                    physical_covariances,
                    device=device,
                    dtype=dtype,
                )
            )
            self.normalization_mean.copy_(
                torch.as_tensor(mean, device=device, dtype=dtype)
            )
            self.normalization_scale.copy_(
                torch.as_tensor(scale, device=device, dtype=dtype)
            )
            self.winning_initialization.fill_(best_initialization)
            self.fitted.fill_(True)

        self._fit_diagnostics = diagnostics
        training_average = self._average_log_likelihood(sequences)
        self.training_log_likelihood.fill_(training_average)
        return self.training_summary()

    def score_offline(self, dataloader):
        """Return average displacement log likelihood on a loader."""
        self._require_fitted()
        sequences = self._collect_sequences(dataloader)
        if not sequences:
            raise RuntimeError("HMM validation found no valid trajectory sequences.")

        with torch.no_grad():
            average = self._average_log_likelihood(sequences)
            self.validation_log_likelihood.fill_(average)
        return average

    def training_summary(self):
        """Return serializable fitting diagnostics for checkpoint metadata."""
        return {
            "training_log_likelihood": float(self.training_log_likelihood),
            "validation_log_likelihood": float(self.validation_log_likelihood),
            "likelihood_units": "physical displacement log density per step",
            "winning_initialization": int(self.winning_initialization),
            "num_initializations": self.num_initializations,
            "normalization": {
                "enabled": self.normalize_displacements,
                "mean": self.normalization_mean.detach().cpu().tolist(),
                "scale": self.normalization_scale.detach().cpu().tolist(),
            },
            "initializations": list(self._fit_diagnostics),
        }

    def _average_log_likelihood(self, sequences):
        total_log_likelihood = 0.0
        total_steps = 0
        with torch.no_grad():
            for sequence in sequences:
                local = sequence.to(
                    device=self.state_means.device,
                    dtype=self.state_means.dtype,
                )
                log_emissions = self._emission_log_probabilities(local)
                log_likelihood, _ = self._filter(log_emissions)
                total_log_likelihood += float(log_likelihood)
                total_steps += int(local.size(0))
        return total_log_likelihood / max(total_steps, 1)

    def forward(self, inputs):
        """Predict raw HMM trajectory and state diagnostics."""
        samples = inputs.get("past_traj", inputs.get("obs_traj"))
        if samples is None:
            raise ValueError("HMM.forward requires past_traj or obs_traj.")
        return self.predict_diagnostics(samples)

    def postprocess(self, raw_output, model_input=None):
        """Return already integrated global-coordinate HMM output."""
        return raw_output

    @torch.no_grad()
    def predict_diagnostics(self, samples):
        """Predict trajectories plus decoded and marginal future states."""
        self._require_fitted()
        trajectories = self._normalize_prediction_samples(samples)

        predicted_positions = []
        predicted_covariances = []
        paths = []
        future_probabilities = []

        for trajectory in trajectories:
            trajectory = trajectory.to(
                device=self.state_means.device,
                dtype=self.state_means.dtype,
            )
            displacement = trajectory[1:] - trajectory[:-1]
            rotation = self._local_to_global_rotation(displacement)
            local_displacement = displacement @ rotation

            log_emissions = self._emission_log_probabilities(local_displacement)
            _, filtered = self._filter(log_emissions)
            final_posterior = filtered[-1]
            state_path, state_probabilities = self._decode_future(
                final_posterior
            )

            local_steps = self.state_means[state_path]
            global_steps = local_steps @ rotation.transpose(-1, -2)
            positions = trajectory[-1] + torch.cumsum(global_steps, dim=0)

            increment_covariance = self.state_covariances[state_path]
            local_position_covariance = torch.cumsum(
                increment_covariance,
                dim=0,
            )
            global_position_covariance = (
                rotation
                @ local_position_covariance
                @ rotation.transpose(-1, -2)
            )
            global_position_covariance = 0.5 * (
                global_position_covariance
                + global_position_covariance.transpose(-1, -2)
            )

            predicted_positions.append(positions)
            predicted_covariances.append(global_position_covariance)
            paths.append(state_path)
            future_probabilities.append(state_probabilities)

        return {
            "pred_traj": torch.stack(predicted_positions),
            "covariance": torch.stack(predicted_covariances),
            "state_path": torch.stack(paths),
            "state_probabilities": torch.stack(future_probabilities),
        }

    @torch.no_grad()
    def predict(self, samples):
        """Return the standardized single-mode TRAJZOO prediction contract."""
        raw = self.predict_diagnostics(samples)
        trajectories = raw["pred_traj"].unsqueeze(-3)
        return {
            "trajectories": trajectories,
            "probabilities": torch.ones(
                trajectories.shape[:-2],
                device=trajectories.device,
                dtype=trajectories.dtype,
            ),
            "covariances": raw["covariance"].unsqueeze(-4),
        }

    def _training_sequence(self, obj):
        past = torch.as_tensor(obj.get("past_traj", []), dtype=torch.float32)
        if past.ndim != 2 or past.size(-1) != self.input_dim:
            return None

        current_state = obj.get("current_state")
        if current_state is not None:
            current = torch.as_tensor(
                current_state.get("center"),
                dtype=torch.float32,
            )
            if current.shape != (self.input_dim,):
                return None
            observation = torch.cat([past, current.unsqueeze(0)], dim=0)
        else:
            observation = past

        if observation.size(0) < self.minimum_observations:
            return None
        observation = observation[-self.obs_len:]

        future = torch.as_tensor(
            obj.get("future_traj", []),
            dtype=torch.float32,
        )
        if future.ndim != 2 or future.size(-1) != self.input_dim:
            return None
        future = future[:self.pred_len]
        if future.size(0) < 1:
            return None

        positions = torch.cat([observation, future], dim=0)
        if not torch.isfinite(positions).all():
            return None
        displacement = positions[1:] - positions[:-1]
        observed_displacement = observation[1:] - observation[:-1]
        rotation = self._local_to_global_rotation(observed_displacement)
        return displacement @ rotation

    def _collect_sequences(self, dataloader):
        sequences = []
        for batch in dataloader:
            processed = self.preprocess(batch)
            sequences.extend(processed["input"]["sequences"])
        return sequences

    def _normalize_training_data(self, values):
        if self.normalize_displacements:
            mean = values.mean(axis=0)
            scale = values.std(axis=0)
            scale = np.maximum(scale, self.normalization_epsilon)
        else:
            mean = np.zeros(self.input_dim, dtype=np.float64)
            scale = np.ones(self.input_dim, dtype=np.float64)
        return (values - mean) / scale, mean, scale

    def _validate_fitted_candidate(self, candidate, score):
        arrays = (
            candidate.startprob_,
            candidate.transmat_,
            candidate.means_,
            candidate.covars_,
        )
        if not np.isfinite(score) or not all(np.isfinite(value).all() for value in arrays):
            raise FloatingPointError("HMM produced nonfinite fitted parameters.")
        if not np.allclose(candidate.startprob_.sum(), 1.0, atol=1e-6):
            raise ValueError("HMM start probabilities do not sum to one.")
        if not np.allclose(candidate.transmat_.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("HMM transition rows do not sum to one.")
        eigenvalues = np.linalg.eigvalsh(candidate.covars_)
        if eigenvalues.min() <= 0.0:
            raise ValueError("HMM produced a non-positive covariance matrix.")

    def _regularize_covariances(self, covariances):
        result = []
        for covariance in covariances:
            covariance = 0.5 * (covariance + covariance.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.maximum(
                eigenvalues,
                self.min_covar * self.normalization_epsilon,
            )
            result.append(
                (eigenvectors * eigenvalues) @ eigenvectors.T
            )
        return np.stack(result)

    def _emission_log_probabilities(self, displacement):
        covariance = 0.5 * (
            self.state_covariances
            + self.state_covariances.transpose(-1, -2)
        )
        identity = torch.eye(
            self.input_dim,
            device=covariance.device,
            dtype=covariance.dtype,
        )
        cholesky = torch.linalg.cholesky(
            covariance + self.min_covar * identity
        )
        difference = displacement.unsqueeze(1) - self.state_means.unsqueeze(0)
        solved = torch.linalg.solve_triangular(
            cholesky.unsqueeze(0),
            difference.unsqueeze(-1),
            upper=False,
        ).squeeze(-1)
        mahalanobis = solved.square().sum(dim=-1)
        log_determinant = 2.0 * torch.log(
            torch.diagonal(cholesky, dim1=-2, dim2=-1)
        ).sum(dim=-1)
        normalizer = self.input_dim * math.log(2.0 * math.pi)
        return -0.5 * (normalizer + log_determinant + mahalanobis)

    def _filter(self, log_emissions):
        log_start = torch.log(
            self.start_probabilities.clamp_min(self.probability_floor)
        )
        log_transition = torch.log(
            self.transition_matrix.clamp_min(self.probability_floor)
        )

        log_alpha = log_start + log_emissions[0]
        normalizer = torch.logsumexp(log_alpha, dim=-1)
        log_alpha = log_alpha - normalizer
        filtered = [torch.exp(log_alpha)]
        log_likelihood = normalizer

        for emission in log_emissions[1:]:
            log_alpha = emission + torch.logsumexp(
                log_alpha.unsqueeze(-1) + log_transition,
                dim=-2,
            )
            normalizer = torch.logsumexp(log_alpha, dim=-1)
            log_alpha = log_alpha - normalizer
            log_likelihood = log_likelihood + normalizer
            filtered.append(torch.exp(log_alpha))

        return log_likelihood, torch.stack(filtered)

    def _decode_future(self, final_posterior):
        transition = self.transition_matrix.clamp_min(self.probability_floor)
        log_transition = torch.log(transition)
        probabilities = []
        distribution = final_posterior
        for _ in range(self.pred_len):
            distribution = distribution @ transition
            distribution = distribution / distribution.sum().clamp_min(
                self.probability_floor
            )
            probabilities.append(distribution)

        scores = torch.log(
            final_posterior.clamp_min(self.probability_floor)
        ).unsqueeze(-1) + log_transition
        best_scores, predecessor = scores.max(dim=0)
        backpointers = [predecessor]

        for _ in range(1, self.pred_len):
            scores = best_scores.unsqueeze(-1) + log_transition
            best_scores, predecessor = scores.max(dim=0)
            backpointers.append(predecessor)

        final_state = int(best_scores.argmax())
        path = [final_state]
        for step in range(self.pred_len - 1, 0, -1):
            final_state = int(backpointers[step][final_state])
            path.append(final_state)
        path.reverse()

        return (
            torch.tensor(
                path,
                device=self.state_means.device,
                dtype=torch.long,
            ),
            torch.stack(probabilities),
        )

    def _local_to_global_rotation(self, displacement):
        heading = torch.zeros(
            (),
            device=displacement.device,
            dtype=displacement.dtype,
        )
        norms = torch.linalg.vector_norm(displacement, dim=-1)
        valid = torch.nonzero(
            norms > self.heading_epsilon,
            as_tuple=False,
        ).flatten()
        if valid.numel() > 0:
            direction = displacement[valid[-1]]
            heading = torch.atan2(direction[1], direction[0])

        cosine = torch.cos(heading)
        sine = torch.sin(heading)
        return torch.stack([
            torch.stack([cosine, -sine]),
            torch.stack([sine, cosine]),
        ])

    def _normalize_prediction_samples(self, samples):
        if isinstance(samples, torch.Tensor):
            dense = samples
        else:
            try:
                dense = torch.as_tensor(samples, dtype=torch.float32)
            except (TypeError, ValueError):
                dense = None

        if dense is None:
            if not isinstance(samples, (list, tuple)):
                raise TypeError("Expected one trajectory or a collection.")
            trajectories = [
                torch.as_tensor(item, dtype=torch.float32)
                for item in samples
            ]
        elif dense.dim() == 2:
            trajectories = [dense]
        elif dense.dim() == 3:
            trajectories = list(dense)
        else:
            raise ValueError("Expected one [T,2] trajectory or a collection.")

        if not trajectories:
            raise ValueError("Prediction received no trajectories.")
        for trajectory in trajectories:
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError("Each HMM trajectory must have shape [T,2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError(
                    "Each HMM trajectory must contain at least two points."
                )
            if not torch.isfinite(trajectory).all():
                raise ValueError("HMM trajectories must contain finite values.")
        return trajectories

    def _require_fitted(self):
        if not bool(self.fitted):
            raise RuntimeError(
                "HMM has not been fitted. Train it and load its checkpoint "
                "before inference."
            )
