#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Context-aware LSTM trajectory prediction."""

import torch
import torch.nn as nn

from core.models.base_model import BaseModel
from core.models.components.context import (
    build_context_residual, category_ids_for_scenes, context_update,
)
from core.models.components.scene import (
    batch_scene_features,
    move_to_device,
    prepare_scene_batch,
    preprocess_scene_batch,
    unbatch_scene_prediction,
)
from core.models.components.trajectory import MLPDecoder
from core.utils.categories import CANONICAL_CLASSES
from core.utils.neural import build_mlp


class ContextLSTM(BaseModel):
    """Direct LSTM predictor with independently optional scene context.

    A registered trajectory encoder processes every valid agent history. Category
    and interaction branches may be configured independently, together, or
    omitted. Each available context vector contributes through an independently
    gated residual branch before direct decoding over the complete future
    horizon. With no context configured, the motion state reaches the decoder
    unchanged.

    Displacement preprocessing pairs with position postprocessing; relative
    position and heading-relative position pair with translation postprocessing.
    Heading features augment observations only, not prediction coordinates. Point,
    Gaussian and bivariate-Gaussian heads follow the
    same contracts as the trajectory-only LSTM.

    Raw input follows the scene layout: ``batch["objects"]`` contains one
    object list per scene. ``preprocess`` creates padded ``[B, N, ...]`` tensors
    and masks, with separate category IDs when category conditioning is enabled.
    ``predict`` removes scene padding and returns the unified trajectory,
    probability, covariance, and track-ID dictionary.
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
        interaction_preprocessor,
        interaction_encoder,
        postprocessor,
        use_category=False,
        category_embedding_dim=8,
    ):
        """Initialize the ContextLSTM components.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Encodes masked agent histories.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            input_dim: Coordinate or displacement feature dimension.
            hidden_dim: Fused-context and decoder dimension.
            dropout: Dropout probability used by the LSTM and decoder MLPs.
            num_modes: Number of trajectory hypotheses per agent.
            decoder_hidden_dim: Hidden dimension of decoder MLPs.
            decoder_num_layers: Number of linear layers in decoder MLPs.
            preprocessor: Converts raw trajectories into model tensors.
            interaction_preprocessor: Optional builder of interaction features.
            interaction_encoder: Optional per-agent interaction encoder.
            postprocessor: Converts predicted displacements to final trajectories.
            use_category: Condition decoding on the agent's canonical category.
            category_embedding_dim: Width of the learned category embedding.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.requested_num_modes = int(num_modes)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.use_category = bool(use_category)
        self.category_embedding_dim = int(category_embedding_dim)
        self.output_dim = (
            None if prediction_head is None else prediction_head.output_dim
        )
        self.single_mode_head = bool(
            getattr(self.prediction_head, "requires_single_mode", False)
        )
        self.num_modes = self.requested_num_modes
        self._validate_parameters()

        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.motion_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )
        self.interaction_dim = (
            0
            if interaction_encoder is None
            else int(interaction_encoder.embedding_dim)
        )
        (
            self.interaction_context_projection,
            self.interaction_context_gate,
        ) = self._build_context_residual(self.interaction_dim)

        self.decoder = MLPDecoder(
            input_dim=self.hidden_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=self.num_modes,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )
        self.confidence_head = (
            build_mlp(
                input_dim=self.hidden_dim,
                output_dim=self.num_modes,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )
            if self.num_modes > 1
            else None
        )

        # Initialize optional category parameters after all shared parameters so
        # toggling the flag preserves their seeded initialization.
        self.category_embedding = (
            nn.Embedding(len(CANONICAL_CLASSES), self.category_embedding_dim)
            if self.use_category else None
        )
        self.category_context_projection, self.category_context_gate = (
            self._build_context_residual(
                self.category_embedding_dim if self.use_category else 0,
            )
        )

    def _validate_parameters(self):
        """Validate model components, dimensions, and optional branch pairs."""
        if self.prediction_head is None:
            raise ValueError("ContextLSTM requires a prediction_head.")
        if self.trajectory_encoder is None:
            raise ValueError("ContextLSTM requires a trajectory_encoder.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("ContextLSTM requires trajectory preprocessing and postprocessing.")
        if (self.interaction_preprocessor is None) != (self.interaction_encoder is None):
            raise ValueError(
                "Interaction preprocessor and encoder must be configured together."
            )
        if self.obs_len < 2 or self.pred_len < 1:
            raise ValueError("obs_len must be at least 2 and pred_len must be positive.")
        if self.input_dim < 1 or self.hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive.")
        observation_dim = self.input_dim + int(
            getattr(self.preprocessor, "observation_dim_offset", 0)
        )
        if int(self.trajectory_encoder.input_dim) != observation_dim:
            raise ValueError(
                "trajectory_encoder.input_dim must match the preprocessor "
                "observation dimension."
            )
        encoder_obs_len = getattr(self.trajectory_encoder, "obs_len", None)
        expected_obs_len = self.obs_len + int(self.preprocessor.sequence_length_offset)
        if encoder_obs_len is not None and int(encoder_obs_len) != expected_obs_len:
            raise ValueError("trajectory_encoder.obs_len does not match preprocessing.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.single_mode_head and self.requested_num_modes != 1:
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")
        if self.category_embedding_dim < 1:
            raise ValueError("category_embedding_dim must be positive.")

    def _build_context_residual(self, context_dim):
        """Build a near-zero gated residual branch for one context family.

        Args:
            context_dim: Width of the context vector, or zero when disabled.

        Returns:
            The residual projection and gate modules, or ``(None, None)``.
        """
        return build_context_residual(self.hidden_dim, context_dim)

    @staticmethod
    def _context_update(motion_hidden, context, projection, gate):
        """Compute one gated residual update from motion and context."""
        return context_update(motion_hidden, context, projection, gate)

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample."""
        return prepare_scene_batch(samples)

    def preprocess(self, batch):
        """Pack shared scene motion, then attach optional category/interaction context."""
        model_batch, scenes = preprocess_scene_batch(
            batch,
            preprocess_object=self._preprocess_object,
            preprocessor=self.preprocessor,
            obs_len=self.obs_len,
            pred_len=self.pred_len,
            input_dim=self.input_dim,
            observation_dim=int(self.trajectory_encoder.input_dim),
            include_obs_traj=self.interaction_preprocessor is not None,
        )
        model_input = model_batch["input"]
        if self.use_category:
            model_input["category_ids"] = category_ids_for_scenes(
                scenes, model_input["agent_mask"].size(1),
            )
        if self.interaction_preprocessor is not None:
            model_input["interaction_features"] = self._prepare_interaction_features(
                model_input["last_position"],
                model_input.pop("obs_traj"),
                model_input["agent_mask"],
                model_batch["metadata"]["num_agents"],
            )
        return model_batch

    def _prepare_interaction_features(
        self,
        last_position,
        obs_traj,
        agent_mask,
        num_agents,
    ):
        """Build and batch optional agent-interaction features.

        Args:
            last_position: Agent positions shaped ``[B, N, input_dim]``.
            obs_traj: Observed positions shaped
                ``[B, N, obs_len, input_dim]``.
            agent_mask: Valid-agent mask shaped ``[B, N]``.
            num_agents: Unpadded agent count for each scene.

        Returns:
            Batched interaction tensors, or ``None`` when interaction
            preprocessing is disabled.
        """
        if self.interaction_preprocessor is None:
            return None
        latest_displacement = obs_traj[:, :, -1] - obs_traj[:, :, -2]
        per_scene = []
        for scene_index, count in enumerate(num_agents):
            features = self.interaction_preprocessor(
                positions=last_position[scene_index, :count],
                agent_mask=agent_mask[scene_index, :count],
                displacements=latest_displacement[scene_index, :count],
            )
            per_scene.append({
                key: value
                for key, value in features.items()
                if torch.is_tensor(value)
            })
        return batch_scene_features(
            per_scene,
            last_position.size(1),
            "Interaction",
        )

    def _encode_motion(self, inputs):
        """Encode each agent's observed motion sequence.

        Args:
            inputs: Model-input dictionary containing ``observation`` and its
                aligned validity mask.

        Returns:
            Motion embeddings shaped ``[B,N,hidden_dim]``.
        """
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"]
        observation_dim = int(self.trajectory_encoder.input_dim)
        if observation.dim() != 4 or observation.size(-1) != observation_dim:
            raise ValueError(
                "observation must have shape [B,N,T,trajectory_encoder.input_dim]."
            )
        if observation_mask.shape != observation.shape[:-1]:
            raise ValueError("observation_mask must have shape [B,N,T].")
        return self.motion_projection(
            self.trajectory_encoder(observation, observation_mask)
        )

    def _encode_interaction(self, inputs, batch_size, num_agents):
        """Encode optional interaction features into one vector per agent.

        Args:
            inputs: Model-input dictionary containing interaction tensors.
            batch_size: Number of scenes.
            num_agents: Padded agent dimension.

        Returns:
            Interaction context shaped ``[B, N, interaction_dim]``, or
            ``None`` when no interaction encoder is configured.
        """
        if self.interaction_encoder is None:
            return None
        interaction_features = inputs["interaction_features"]
        if not isinstance(interaction_features, dict):
            raise TypeError(
                "inputs['interaction_features'] must be a tensor dictionary."
            )
        interaction_context = self.interaction_encoder(
            interaction_features
        )
        if interaction_context.shape != (
            batch_size,
            num_agents,
            self.interaction_dim,
        ):
            raise ValueError(
                "Interaction encoder must return [B, N, D]."
            )
        return interaction_context

    def _fuse_context(self, inputs):
        """Fuse motion with independently optional category and interaction context.

        Args:
            inputs: Preprocessed model-input dictionary.

        Returns:
            Masked fused agent embeddings.
        """
        motion_hidden = self._encode_motion(inputs)
        batch_size, num_agents = motion_hidden.shape[:2]
        fused = motion_hidden
        if self.use_category:
            category_ids = inputs["category_ids"]
            if category_ids.shape != inputs["agent_mask"].shape:
                raise ValueError("category_ids must have shape [B,N].")
            category_context = self.category_embedding(category_ids)
            fused = fused + self._context_update(
                motion_hidden,
                category_context,
                self.category_context_projection,
                self.category_context_gate,
            )
        interaction_context = self._encode_interaction(
            inputs,
            batch_size,
            num_agents,
        )
        if interaction_context is not None:
            fused = fused + self._context_update(
                motion_hidden,
                interaction_context,
                self.interaction_context_projection,
                self.interaction_context_gate,
            )
        agent_mask = inputs["agent_mask"]
        fused = fused * agent_mask.to(
            device=fused.device,
            dtype=fused.dtype,
        ).unsqueeze(-1)
        return fused

    def postprocess(self, raw_output, model_input):
        """Convert raw predictions to the configured output format.

        Args:
            raw_output: Dictionary returned by ``forward``.
            model_input: Preprocessed input containing agent anchor positions.

        Returns:
            Postprocessed prediction dictionary, or ``raw_output`` when no
            postprocessor is configured.
        """
        if isinstance(raw_output, dict):
            prediction = {
                "trajectories": raw_output["pred_trajs"],
                "probabilities": raw_output["confidences"],
                "covariances": None,
            }
        else:
            trajectories = raw_output[..., : self.input_dim].unsqueeze(-3)
            covariances = None
            if raw_output.size(-1) == 4:
                covariances = torch.diag_embed(
                    torch.exp(raw_output[..., 2:4])
                ).unsqueeze(-4)
            elif raw_output.size(-1) == 5:
                variance_x = torch.exp(raw_output[..., 2])
                variance_y = torch.exp(raw_output[..., 3])
                covariance_xy = raw_output[..., 4] * torch.sqrt(
                    variance_x * variance_y
                )
                covariances = torch.stack(
                    [variance_x, covariance_xy, covariance_xy, variance_y],
                    dim=-1,
                ).reshape(*raw_output.shape[:-1], 2, 2).unsqueeze(-4)
            elif raw_output.size(-1) != self.input_dim:
                raise ValueError(
                    "ContextLSTM output has an unsupported channel dimension."
                )
            prediction = {
                "trajectories": trajectories,
                "probabilities": None,
                "covariances": covariances,
            }
        output = self.postprocessor.process(
            prediction, model_input["last_position"]
        )
        return output

    @torch.no_grad()
    def predict(self, samples):
        """Predict trajectories for a scene batch or canonical sample.

        Args:
            samples: SceneLoader batch or canonical scene sample.

        Returns:
            Absolute trajectory hypotheses, probabilities, optional
            covariances and aligned track IDs.
        """
        batch = self.prepare_batch(samples)
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = move_to_device(
            model_batch["input"],
            device,
        )
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        valid_agents = model_input["agent_mask"]
        prediction = unbatch_scene_prediction(output, valid_agents, model_batch["metadata"])
        return move_to_device(prediction, torch.device("cpu"))

    def forward(self, inputs):
        """Decode multimodal trajectories and confidence scores.

        Args:
            inputs: Preprocessed trajectories and masks, with optional category
                IDs and interaction tensors.

        Returns:
            One per-step head tensor or a multimodal point prediction with
            confidence scores.
        """
        latent = self._fuse_context(inputs)
        features = self.decoder(latent)
        pred_trajs = self.prediction_head(features)
        if self.num_modes == 1:
            return pred_trajs.squeeze(-3)
        conf_logits = self.confidence_head(latent)
        confidences = torch.softmax(conf_logits, dim=-1)
        agent_mask = inputs["agent_mask"]
        trajectory_mask = agent_mask.to(pred_trajs).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        confidence_mask = agent_mask.to(conf_logits).unsqueeze(-1)
        return {
            "pred_trajs": pred_trajs * trajectory_mask,
            "conf_logits": conf_logits * confidence_mask,
            "confidences": confidences * confidence_mask,
        }
