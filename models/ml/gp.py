#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gpytorch
import torch

from models.base_model import BaseModel


class _MultitaskGP(gpytorch.models.ExactGP):
    """Vector-valued GP with shared temporal and task kernels."""

    def __init__(
        self,
        train_x,
        train_y,
        likelihood,
        input_dim,
        smooth_kernel,
        matern_nu,
        task_rank,
        initial_lengthscale,
    ):
        super().__init__(train_x, train_y, likelihood)
        self.input_dim = int(input_dim)
        self.smooth_kernel = str(smooth_kernel)
        self.matern_nu = float(matern_nu)
        self.task_rank = int(task_rank)
        self.initial_lengthscale = float(initial_lengthscale)
        self._validate_parameters()

        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ZeroMean(),
            num_tasks=self.input_dim,
        )
        if self.smooth_kernel == "rbf":
            nonlinear_kernel = gpytorch.kernels.RBFKernel()
        elif self.smooth_kernel == "matern":
            nonlinear_kernel = gpytorch.kernels.MaternKernel(
                nu=self.matern_nu
            )
        else:
            nonlinear_kernel = gpytorch.kernels.RQKernel()
        nonlinear_kernel.initialize(lengthscale=self.initial_lengthscale)

        temporal_kernel = gpytorch.kernels.LinearKernel() + nonlinear_kernel
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            temporal_kernel,
            num_tasks=self.input_dim,
            rank=self.task_rank,
        )

    def _validate_parameters(self):
        """Validate configured multitask-GP parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.smooth_kernel not in {"rbf", "matern", "rational_quadratic"}:
            raise ValueError(
                "smooth_kernel must be rbf, matern, or rational_quadratic."
            )
        if not 1 <= self.task_rank <= self.input_dim:
            raise ValueError("task_rank must be between 1 and input_dim.")
        if self.initial_lengthscale <= 0.0:
            raise ValueError("initial_lengthscale must be positive.")

    def forward(self, time):
        mean = self.mean_module(time)
        covariance = self.covar_module(time)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean, covariance)


class GP(BaseModel):
    """Globally trained multitask Gaussian-process predictor.

    Trajectories are translated so their final observed position is the
    origin. A linear temporal kernel models persistent motion while an RBF,
    Matérn, or rational-quadratic kernel models nonlinear motion.
    ``MultitaskKernel`` learns the correlations between all ``input_dim``
    coordinate tasks.

    Training learns one shared set of kernel, coregionalization, and
    likelihood parameters from independent trajectory batches. Inference does
    not optimize parameters: it conditions the trained GP on each supplied
    observation and evaluates the latent posterior at future timestamps.
    Returned covariances exclude observation noise.
    """

    minimum_observations = 2

    def __init__(
        self,
        obs_len,
        pred_len,
        input_dim,
        smooth_kernel,
        matern_nu,
        task_rank,
        initial_lengthscale,
        initial_noise,
        jitter,
        preprocessor,
        postprocessor,
    ):
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.smooth_kernel = str(smooth_kernel)
        self.matern_nu = float(matern_nu)
        self.task_rank = self.input_dim if task_rank is None else int(task_rank)
        self.initial_lengthscale = float(initial_lengthscale)
        self.initial_noise = float(initial_noise)
        self.jitter = float(jitter)

        self._validate_parameters()
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=self.input_dim,
            rank=0,
            has_global_noise=True,
            has_task_noise=False,
            noise_constraint=gpytorch.constraints.GreaterThan(1e-8),
        )
        likelihood.initialize(noise=self.initial_noise)

        sequence_len = self.obs_len + self.pred_len
        dummy_time = torch.zeros(1, sequence_len, 1)
        dummy_target = torch.zeros(1, sequence_len, self.input_dim)
        self.gp = _MultitaskGP(
            train_x=dummy_time,
            train_y=dummy_target,
            likelihood=likelihood,
            input_dim=self.input_dim,
            smooth_kernel=self.smooth_kernel,
            matern_nu=self.matern_nu,
            task_rank=self.task_rank,
            initial_lengthscale=self.initial_lengthscale,
        )

    def _validate_parameters(self):
        """Validate configured Gaussian-process parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.obs_len < self.minimum_observations:
            raise ValueError("GP requires obs_len >= 2.")
        if self.pred_len < 1:
            raise ValueError("GP requires pred_len >= 1.")
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive.")
        if not 1 <= self.task_rank <= self.input_dim:
            raise ValueError("task_rank must be between 1 and input_dim.")
        if self.initial_lengthscale <= 0.0:
            raise ValueError("initial_lengthscale must be positive.")
        if self.initial_noise <= 0.0:
            raise ValueError("initial_noise must be positive.")
        if self.jitter <= 0.0:
            raise ValueError("jitter must be positive.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("GP requires relative-position preprocessing and translation postprocessing.")

    @property
    def likelihood(self):
        return self.gp.likelihood

    def prepare_batch(self, samples):
        """Convert supported public inputs into a raw track-layout batch.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, D]``, or a dense or variable-length trajectory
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
                    "Trajectory tensors must have shape [T, D] or [N, T, D]."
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
                    "Expected one [T, D] trajectory or a collection of them."
                )
        else:
            raise TypeError(
                "GP prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError(
                    f"Each GP trajectory must have shape [T, {self.input_dim}]."
                )
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError("Each GP trajectory must contain at least two points.")
            objects.append({
                "track_id": None,
                "past_traj": trajectory.tolist(),
                "current_state": None,
                "future_traj": None,
            })

        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Prepare observed histories and optional complete training targets.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Model batch containing observed histories, translation
                anchors, track IDs, and complete trajectories when future
                supervision is available.
        """
        if not isinstance(batch, dict):
            raise TypeError("GP.preprocess expects a batch dict.")
        if batch["layout"] != "track":
            raise ValueError("GP expects the track dataloader layout.")

        observations = []
        observation_masks = []
        anchors = []
        prediction_track_ids = []
        trajectories = []
        track_ids = []
        class_names = []
        selected_indices = []
        objects = batch["objects"]

        for object_index, obj in enumerate(objects):
            processed = self.preprocessor.process(
                past_traj=obj["past_traj"],
                current_state=obj["current_state"],
                future_traj=obj["future_traj"],
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                continue

            observations.append(processed["obs_traj"])
            observation_masks.append(processed["obs_mask"])
            anchors.append(processed["last_position"])
            prediction_track_ids.append(obj["track_id"])

            if "future_traj" not in processed:
                continue
            full_trajectory = torch.cat(
                [processed["obs_traj"], processed["future_traj"]], dim=0
            )
            trajectories.append(full_trajectory)
            track_ids.append(obj["track_id"])
            class_names.append(obj["agent_class"])
            selected_indices.append(object_index)

        if not observations:
            raise ValueError("GP received no usable observed trajectories.")

        relative_trajectory = (
            torch.stack(trajectories)
            if trajectories
            else torch.empty(
                0,
                self.obs_len + self.pred_len,
                self.input_dim,
                dtype=torch.float32,
            )
        )
        times = self._training_times(relative_trajectory)
        valid_mask = torch.ones(
            relative_trajectory.shape[:-1], dtype=torch.bool
        )

        model_batch = dict(batch)
        model_batch["input"] = {
            "times": times,
            "targets": relative_trajectory,
            "observations": torch.stack(observations),
            "observation_mask": torch.stack(observation_masks),
            "last_position": torch.stack(anchors),
            "track_ids": prediction_track_ids,
        }
        model_batch["output"] = {
            "target": relative_trajectory,
            "mask": valid_mask,
        }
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

    def forward(self, inputs):
        """Return the latent GP distribution used by marginal likelihood."""
        times = inputs["times"]
        targets = inputs["targets"]
        self.gp.set_train_data(inputs=times, targets=targets, strict=False)

        # The GPyTorch base model must evaluate its training inputs in training
        # mode to return the latent prior consumed by the marginal likelihood.
        # This is also the correct validation objective; GP has no dropout or
        # batch norm.
        self.gp.train()
        self.likelihood.train()
        with gpytorch.settings.cholesky_jitter(self.jitter):
            latent_distribution = self.gp(times)
        return {
            "latent_distribution": latent_distribution,
            "likelihood": self.likelihood,
        }

    def postprocess(self, raw_output, model_input):
        """Translate relative GP means while preserving latent covariance."""
        return self.postprocessor.process(
            raw_output,
            model_input["last_position"],
        )

    @torch.no_grad()
    def predict(self, samples):
        """Condition on observed trajectories and return one Gaussian future.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, D]``, or a trajectory collection.

        Returns:
            dict: Absolute single-mode trajectories, per-step covariance,
                ``None`` probabilities, and aligned track IDs.
        """
        prepared = self.preprocess(self.prepare_batch(samples))
        inputs = prepared["input"]

        grouped = {}
        for sample_index, (observation, mask) in enumerate(
            zip(inputs["observations"], inputs["observation_mask"])
        ):
            observation = observation[mask]
            grouped.setdefault(observation.size(0), []).append(
                (sample_index, observation)
            )

        num_trajectories = inputs["observations"].size(0)
        means = [None] * num_trajectories
        covariances = [None] * num_trajectories
        for group in grouped.values():
            indices, values = zip(*group)
            group_mean, group_covariance = self._predict_dense(torch.stack(values))
            for row, sample_index in enumerate(indices):
                means[sample_index] = group_mean[row]
                covariances[sample_index] = group_covariance[row]

        parameter = next(self.parameters())
        raw_output = {
            "trajectories": torch.stack(means).unsqueeze(1),
            "probabilities": None,
            "covariances": torch.stack(covariances).unsqueeze(1),
        }
        model_input = {
            "last_position": inputs["last_position"].to(
                device=parameter.device,
                dtype=parameter.dtype,
            ),
        }
        output = self.postprocess(raw_output, model_input)
        return {
            "trajectories": output["trajectories"],
            "probabilities": output["probabilities"],
            "covariances": output["covariances"],
            "track_ids": inputs["track_ids"],
        }

    def _predict_dense(self, observations):
        parameter = next(self.parameters())
        observations = observations.to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        batch_size, obs_len, _ = observations.shape

        observed_times = torch.arange(
            -(obs_len - 1),
            1,
            device=observations.device,
            dtype=observations.dtype,
        ).view(1, obs_len, 1).expand(batch_size, -1, -1)
        future_times = torch.arange(
            1,
            self.pred_len + 1,
            device=observations.device,
            dtype=observations.dtype,
        ).view(1, self.pred_len, 1).expand(batch_size, -1, -1)

        self.gp.set_train_data(
            inputs=observed_times,
            targets=observations,
            strict=False,
        )
        self.gp.eval()
        self.likelihood.eval()
        with gpytorch.settings.cholesky_jitter(self.jitter):
            posterior = self.gp(future_times)
            per_step = posterior.to_data_independent_dist(jitter_val=self.jitter)

        return posterior.mean, per_step.covariance_matrix

    def _training_times(self, trajectories):
        sequence_len = self.obs_len + self.pred_len
        time = torch.arange(
            -(self.obs_len - 1),
            self.pred_len + 1,
            dtype=trajectories.dtype,
            device=trajectories.device,
        )
        return time.view(1, sequence_len, 1).expand(
            trajectories.size(0), -1, -1
        )
