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
        preprocessor,
        postprocessor,
    ):
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )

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
        if self.preprocessor is None:
            raise ValueError("HMM requires displacement preprocessing.")
        if self.postprocessor is None:
            raise ValueError("HMM requires absolute trajectory postprocessing.")

    def prepare_batch(self, samples):
        """Convert supported public inputs into a raw track-layout batch.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, 2]``, or a dense or variable-length trajectory
                collection.

        Returns:
            dict: Raw track-layout batch containing ``layout`` and ``objects``.
        """
        if isinstance(samples, dict):
            objects = samples["objects"]
            if not isinstance(objects, (list, tuple)):
                raise TypeError("A dataset sample must contain an objects list.")

            objects = [obj for obj in objects if obj["use_as_past"]]
            if not objects:
                raise ValueError("The dataset sample contains no usable track objects.")

            batch = dict(samples)
            batch["layout"] = "track"
            batch["objects"] = objects
            return batch

        if torch.is_tensor(samples):
            if samples.dim() == 2:
                trajectories = [samples]
            elif samples.dim() == 3:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Trajectory tensors must have shape [T, 2] or [N, T, 2]."
                )
        elif isinstance(samples, (list, tuple)):
            if not samples:
                raise ValueError("Prediction received no trajectories.")

            first = torch.as_tensor(samples[0])
            if first.dim() == 1:
                trajectories = [samples]
            elif first.dim() == 2:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Expected one [T, 2] trajectory or a collection of them."
                )
        else:
            raise TypeError(
                "HMM prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError("Each HMM trajectory must have shape [T, 2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError(
                    "Each HMM trajectory must contain at least two points."
                )
            if not torch.isfinite(trajectory).all():
                raise ValueError("HMM trajectories must contain finite values.")
            objects.append({
                "track_id": None,
                "past_traj": trajectory.tolist(),
                "current_state": None,
                "future_traj": None,
            })

        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Prepare agent-aligned displacement sequences.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Observed local displacements for inference, optional complete
                local sequences for offline fitting, reconstruction data, and
                aligned track IDs.
        """
        if not isinstance(batch, dict):
            raise TypeError("HMM.preprocess expects a batch dict.")
        if batch["layout"] != "track":
            raise ValueError("HMM expects the track dataloader layout.")

        sequences = []
        observed_displacements = []
        rotations = []
        last_positions = []
        track_ids = []
        for obj in batch["objects"]:
            processed = self.preprocessor.process(
                past_traj=obj["past_traj"],
                current_state=obj["current_state"],
                future_traj=obj["future_traj"],
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                continue

            num_observations = int(processed["obs_mask"].sum())
            observed = processed["obs_disp"][-(num_observations - 1):]
            if not torch.isfinite(observed).all():
                continue
            rotation = self._rotation_from_observed_displacements(observed)

            observed_displacements.append(observed @ rotation)
            rotations.append(rotation)
            last_positions.append(processed["last_position"])
            track_ids.append(obj["track_id"])

            if "future_disp" in processed:
                future = processed["future_disp"][processed["future_mask"]]
                sequence = torch.cat([observed, future], dim=0)
                if torch.isfinite(sequence).all():
                    sequences.append(sequence @ rotation)

        if not observed_displacements:
            raise ValueError("HMM received no usable observed trajectories.")

        return {
            "input": {
                "sequences": sequences,
                "observed_displacements": observed_displacements,
                "rotations": torch.stack(rotations),
                "last_positions": torch.stack(last_positions),
            },
            "output": {},
            "metadata": {"track_ids": track_ids},
        }

    def fit_offline(self, dataloader):
        """Fit several deterministic EM initializations and keep the best.

        Args:
            dataloader: Track-layout training dataloader.

        Returns:
            dict: Serializable training diagnostics for the selected fit.
        """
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
        return self._fit_summary()

    def score_offline(self, dataloader):
        """Evaluate average displacement log likelihood.

        Args:
            dataloader: Track-layout validation dataloader.

        Returns:
            dict: Validation log likelihood and its units.
        """
        self._require_fitted()
        sequences = self._collect_sequences(dataloader)
        if not sequences:
            raise RuntimeError("HMM validation found no valid trajectory sequences.")

        with torch.no_grad():
            average = self._average_log_likelihood(sequences)
            self.validation_log_likelihood.fill_(average)
        return {
            "log_likelihood_per_step": average,
            "units": "physical displacement log density per step",
        }

    def _fit_summary(self):
        """Build checkpoint-safe fitting diagnostics.

        Args:
            None.

        Returns:
            dict: Training score, selected initialization, normalization
                values, and per-initialization diagnostics.
        """
        return {
            "log_likelihood_per_step": float(self.training_log_likelihood),
            "units": "physical displacement log density per step",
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
        """Average sequence log likelihood over displacement timesteps.

        Args:
            sequences (list[torch.Tensor]): Agent-aligned displacement
                sequences with shape ``[T_i, 2]``.

        Returns:
            float: Total log likelihood divided by the number of timesteps.
        """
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
        """Decode future local displacement distributions.

        Args:
            inputs (dict): Agent-aligned observed displacement sequences.

        Returns:
            dict: Local future displacement means, covariance matrices, and
                decoded hidden-state paths.
        """
        self._require_fitted()
        predicted_displacements = []
        increment_covariances = []
        state_paths = []

        for displacement in inputs["observed_displacements"]:
            displacement = displacement.to(
                device=self.state_means.device,
                dtype=self.state_means.dtype,
            )
            log_emissions = self._emission_log_probabilities(displacement)
            _, filtered = self._filter(log_emissions)
            state_path = self._decode_future_path(filtered[-1])

            predicted_displacements.append(self.state_means[state_path])
            increment_covariances.append(self.state_covariances[state_path])
            state_paths.append(state_path)

        return {
            "displacements": torch.stack(predicted_displacements),
            "increment_covariances": torch.stack(increment_covariances),
            "state_paths": torch.stack(state_paths),
        }

    def postprocess(self, raw_output, model_input=None):
        """Rotate local increments and reconstruct world-frame Gaussians.

        Args:
            raw_output (dict): Local displacement means and covariances.
            model_input (dict): Per-track rotations and absolute anchors.

        Returns:
            dict: Absolute future trajectories and accumulated positional
                covariance matrices.
        """
        local_steps = raw_output["displacements"]
        local_covariances = raw_output["increment_covariances"]
        rotations = model_input["rotations"].to(
            device=local_steps.device,
            dtype=local_steps.dtype,
        )
        anchors = model_input["last_positions"].to(
            device=local_steps.device,
            dtype=local_steps.dtype,
        )

        inverse_rotations = rotations.transpose(-1, -2)
        world_steps = local_steps @ inverse_rotations
        world_covariances = (
            rotations.unsqueeze(-3)
            @ local_covariances
            @ inverse_rotations.unsqueeze(-3)
        )
        world_covariances = 0.5 * (
            world_covariances
            + world_covariances.transpose(-1, -2)
        )

        return self.postprocessor.process({
            "pred_trajs": world_steps,
            "covariances": world_covariances,
            "state_paths": raw_output["state_paths"],
        }, anchors)

    @torch.no_grad()
    def predict(self, samples):
        """Predict one absolute Gaussian future per supplied track.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, 2]``, or a trajectory collection.

        Returns:
            dict: Absolute single-mode trajectories, accumulated covariance,
                ``None`` probabilities, and aligned track IDs.
        """
        prepared = self.preprocess(self.prepare_batch(samples))
        model_input = prepared["input"]
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        trajectories = output["pred_trajs"].unsqueeze(1)
        return {
            "trajectories": trajectories,
            "probabilities": None,
            "covariances": output["covariances"].unsqueeze(1),
            "track_ids": prepared["metadata"]["track_ids"],
        }

    def _collect_sequences(self, dataloader):
        """Collect preprocessed training sequences from a track dataloader.

        Args:
            dataloader: Iterable of raw track-layout batches.

        Returns:
            list[torch.Tensor]: Agent-aligned complete displacement sequences.
        """
        sequences = []
        for batch in dataloader:
            processed = self.preprocess(batch)
            sequences.extend(processed["input"]["sequences"])
        return sequences

    def _normalize_training_data(self, values):
        """Normalize concatenated displacement observations for EM fitting.

        Args:
            values (numpy.ndarray): Displacements shaped ``[M, 2]``.

        Returns:
            tuple: Normalized displacements, physical mean, and physical scale.
        """
        if self.normalize_displacements:
            mean = values.mean(axis=0)
            scale = values.std(axis=0)
            scale = np.maximum(scale, self.normalization_epsilon)
        else:
            mean = np.zeros(self.input_dim, dtype=np.float64)
            scale = np.ones(self.input_dim, dtype=np.float64)
        return (values - mean) / scale, mean, scale

    def _validate_fitted_candidate(self, candidate, score):
        """Validate one fitted hmmlearn candidate.

        Args:
            candidate: Fitted ``hmmlearn.hmm.GaussianHMM`` instance.
            score (float): Candidate training log likelihood.

        Returns:
            None.
        """
        arrays = (
            candidate.startprob_,
            candidate.transmat_,
            candidate.means_,
            candidate.covars_,
        )
        if not np.isfinite(score) or not all(
            np.isfinite(value).all() for value in arrays
        ):
            raise FloatingPointError("HMM produced nonfinite fitted parameters.")
        if not np.allclose(candidate.startprob_.sum(), 1.0, atol=1e-6):
            raise ValueError("HMM start probabilities do not sum to one.")
        if not np.allclose(candidate.transmat_.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("HMM transition rows do not sum to one.")
        eigenvalues = np.linalg.eigvalsh(candidate.covars_)
        if eigenvalues.min() <= 0.0:
            raise ValueError("HMM produced a non-positive covariance matrix.")

    def _regularize_covariances(self, covariances):
        """Symmetrize and floor fitted physical covariance eigenvalues.

        Args:
            covariances (numpy.ndarray): State covariances shaped ``[S,2,2]``.

        Returns:
            numpy.ndarray: Positive-definite covariances with the same shape.
        """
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
        """Evaluate every displacement under every Gaussian state.

        Args:
            displacement (torch.Tensor): Local displacements shaped ``[T,2]``.

        Returns:
            torch.Tensor: State log densities shaped ``[T,num_states]``.
        """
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
        """Run normalized log-domain HMM forward filtering.

        Args:
            log_emissions (torch.Tensor): State log densities shaped
                ``[T,num_states]``.

        Returns:
            tuple: Sequence log likelihood and filtered state probabilities
                shaped ``[T,num_states]``.
        """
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

    def _decode_future_path(self, final_posterior):
        """Decode the most likely future hidden-state sequence.

        Args:
            final_posterior (torch.Tensor): Filtered state probabilities at the
                final observed displacement, shaped ``[num_states]``.

        Returns:
            torch.Tensor: Viterbi state path shaped ``[pred_len]``.
        """
        transition = self.transition_matrix.clamp_min(self.probability_floor)
        log_transition = torch.log(transition)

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

        return torch.tensor(
            path,
            device=self.state_means.device,
            dtype=torch.long,
        )

    def _rotation_from_observed_displacements(self, displacement):
        """Construct the row-vector rotation from world to agent coordinates.

        Args:
            displacement (torch.Tensor): Observed world-frame displacement
                sequence shaped ``[T, 2]``.

        Returns:
            torch.Tensor: Rotation matrix shaped ``[2, 2]``. Multiplying a
                world-frame row vector by this matrix produces local coordinates.
        """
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

    def _require_fitted(self):
        """Require fitted HMM parameters before scoring or prediction.

        Args:
            None.

        Returns:
            None.
        """
        if not bool(self.fitted):
            raise RuntimeError(
                "HMM has not been fitted. Train it and load its checkpoint "
                "before inference."
            )
