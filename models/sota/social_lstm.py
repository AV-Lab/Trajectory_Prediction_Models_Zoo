#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SocialLSTM trajectory prediction with a paper-faithful recurrent core.

The model recurrently embeds each pedestrian's relative position together
with a spatial grid of neighboring hidden states. Grid assignment always uses
world-frame positions, while recurrent position inputs remain translated by
each agent's final observed position. The prediction head can emit either the
paper's bivariate Gaussian or a deterministic point ablation.
"""

import torch
import torch.nn as nn

from models.base_model import BaseModel


class SocialLSTM(BaseModel):
    """Shared recurrent pedestrian model with hidden-state social pooling.

    Every agent uses the same position embedding, social-grid embedding,
    recurrent cell, and trajectory prediction head. At each observed or
    decoded timestep, neighboring agents' previous hidden states are placed
    into a target-centered world-coordinate grid and summed per cell. The
    flattened grid embedding is concatenated with the target's
    relative-position embedding before the recurrent update.

    Training and validation use available future positions as recurrent
    teacher-forcing inputs. Public prediction is fully autoregressive and
    feeds each predicted bivariate mean into the next recurrent step.
    """

    def __init__(
        self,
        prediction_head,
        interaction_preprocessor,
        interaction_encoder,
        obs_len,
        pred_len,
        input_dim,
        embedding_dim,
        hidden_dim,
        preprocessor,
        postprocessor,
    ):
        """Initialize SocialLSTM and its composed components.

        Args:
            prediction_head: Bivariate Gaussian projection operating on the
                recurrent hidden state.
            interaction_preprocessor: Builds summed hidden-state grids from
                one scene's world positions and previous hidden states.
            interaction_encoder: Embeds flattened hidden-state grids.
            obs_len: Number of observed positions per agent.
            pred_len: Number of future positions to predict.
            input_dim: Position dimension; SocialLSTM requires two.
            embedding_dim: Size of the relative-position embedding.
            hidden_dim: Size of the shared recurrent hidden and cell states.
            preprocessor: Converts world trajectories to relative positions.
            postprocessor: Translates relative predicted means back to world
                coordinates.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.prediction_head = prediction_head
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self._validate_parameters()

        self.position_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        recurrent_input_dim = (
            self.embedding_dim
            + int(self.interaction_encoder.embedding_dim)
        )
        self.recurrent_cell = nn.LSTMCell(
            input_size=recurrent_input_dim,
            hidden_size=self.hidden_dim,
        )

    def _validate_parameters(self):
        """Validate configured SocialLSTM parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError("SocialLSTM requires a prediction_head.")
        if self.interaction_preprocessor is None:
            raise ValueError(
                "SocialLSTM requires a hidden-state-grid preprocessor."
            )
        if self.interaction_encoder is None:
            raise ValueError("SocialLSTM requires a social-pooling encoder.")
        if self.input_dim != 2:
            raise ValueError("SocialLSTM requires input_dim=2.")
        if int(self.prediction_head.output_dim) not in {2, 5}:
            raise ValueError(
                "SocialLSTM requires a point or bivariate Gaussian "
                "prediction head."
            )
        if (
            int(self.interaction_preprocessor.hidden_state_dim)
            != self.hidden_dim
        ):
            raise ValueError(
                "Hidden-state-grid dimension must match model hidden_dim."
            )
        if int(self.interaction_encoder.hidden_state_dim) != self.hidden_dim:
            raise ValueError(
                "Social-pooling hidden-state dimension must match model "
                "hidden_dim."
            )

    def preprocess(self, batch):
        """Convert a scene-layout batch into aligned SocialLSTM tensors.

        Objects are never removed here. If trajectory preprocessing fails, the
        object's padded slot remains present with ``agent_mask=False`` so
        prediction indices stay aligned with the loader-selected scene.

        Args:
            batch: Scene-layout dictionary containing selected per-scene
                ``objects`` and original ``samples``.

        Returns:
            A copy of ``batch`` containing model ``input``, loss ``output``,
            and object-alignment ``metadata`` dictionaries.
        """
        if self.preprocessor is None:
            raise ValueError(
                "SocialLSTM requires a relative-position preprocessor."
            )
        if not isinstance(batch, dict):
            raise TypeError("SocialLSTM.preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("SocialLSTM expects the scene dataloader layout.")

        scenes = batch.get("objects", [])
        batch_size = len(scenes)
        max_agents = max(
            max((len(scene) for scene in scenes), default=0),
            1,
        )
        tensors = self._collect_scene_tensors(
            scenes=scenes,
            batch_size=batch_size,
            max_agents=max_agents,
        )
        training_mask = (
            tensors["future_mask"]
            & tensors["target_agent"].unsqueeze(-1)
            & tensors["agent_mask"].unsqueeze(-1)
        )

        model_batch = dict(batch)
        model_batch["input"] = {
            "obs_traj": tensors["obs_traj"],
            "obs_mask": tensors["obs_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "context_mask": tensors["context_mask"],
            "future_traj": tensors["future_traj"],
            "future_mask": tensors["future_mask"],
            "pred_len": self.pred_len,
        }
        model_batch["output"] = {
            "target": tensors["future_traj"],
            "mask": training_mask,
            "future_traj": tensors["future_traj"],
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "target_agent": tensors["target_agent"],
        }
        model_batch["metadata"] = self._build_metadata(batch, scenes)
        return model_batch

    def _collect_scene_tensors(self, scenes, batch_size, max_agents):
        """Preprocess objects into padded scene tensors.

        Args:
            scenes: Loader-selected object lists, one list per scene.
            batch_size: Number of scenes.
            max_agents: Padded agent dimension shared by the batch.

        Returns:
            Dictionary containing relative observations and futures, masks,
            world-position anchors, and per-agent role flags.
        """
        tensors = {
            "obs_traj": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len,
                self.input_dim,
            ),
            "obs_mask": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len,
                dtype=torch.bool,
            ),
            "last_position": torch.zeros(
                batch_size,
                max_agents,
                self.input_dim,
            ),
            "future_traj": torch.zeros(
                batch_size,
                max_agents,
                self.pred_len,
                self.input_dim,
            ),
            "future_mask": torch.zeros(
                batch_size,
                max_agents,
                self.pred_len,
                dtype=torch.bool,
            ),
            "agent_mask": torch.zeros(
                batch_size,
                max_agents,
                dtype=torch.bool,
            ),
            "context_mask": torch.zeros(
                batch_size,
                max_agents,
                dtype=torch.bool,
            ),
            "target_agent": torch.zeros(
                batch_size,
                max_agents,
                dtype=torch.bool,
            ),
        }

        for scene_index, objects in enumerate(scenes):
            for agent_index, obj in enumerate(objects):
                tensors["context_mask"][scene_index, agent_index] = bool(
                    obj.get("use_as_context", True)
                )
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
                processed = self.preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue

                tensors["obs_traj"][scene_index, agent_index] = processed[
                    "obs_traj"
                ]
                tensors["obs_mask"][scene_index, agent_index] = processed[
                    "obs_mask"
                ]
                tensors["last_position"][scene_index, agent_index] = processed[
                    "last_position"
                ]
                tensors["agent_mask"][scene_index, agent_index] = True
                if "future_traj" in processed:
                    tensors["future_traj"][
                        scene_index,
                        agent_index,
                    ] = processed["future_traj"]
                    tensors["future_mask"][
                        scene_index,
                        agent_index,
                    ] = processed["future_mask"]
        return tensors

    @staticmethod
    def _build_metadata(batch, scenes):
        """Build identifiers and loader-selection alignment metadata.

        Args:
            batch: Original scene-layout batch.
            scenes: Loader-selected object lists.

        Returns:
            Dictionary containing identifiers, selected source indices, and
            selected/original agent counts.
        """
        selected_indices = batch.get("selected_indices")
        if selected_indices is None:
            selected_indices = [
                list(range(len(objects)))
                for objects in scenes
            ]
        num_objects = batch.get("num_objects")
        if num_objects is None:
            samples = batch.get("samples", [])
            num_objects = [
                len(sample.get("objects", []))
                if isinstance(sample, dict)
                else len(scenes[index])
                for index, sample in enumerate(samples)
            ]
            if len(num_objects) != len(scenes):
                num_objects = [len(objects) for objects in scenes]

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
            "num_agents": [len(objects) for objects in scenes],
            "num_objects": num_objects,
        }

    def _social_embedding(
        self,
        world_positions,
        hidden_states,
        agent_mask,
        context_mask,
    ):
        """Build and encode social grids for a batch of scenes.

        Args:
            world_positions: Current world positions shaped ``[B, N, 2]``.
            hidden_states: Previous hidden states shaped ``[B, N, H]``.
            agent_mask: Current valid-target mask shaped ``[B, N]``.
            context_mask: Current valid-context mask shaped ``[B, N]``.

        Returns:
            Social embeddings shaped ``[B, N, social_embedding_dim]``.
        """
        per_scene = [
            self.interaction_preprocessor(
                positions=world_positions[scene_index],
                agent_mask=agent_mask[scene_index],
                hidden_states=hidden_states[scene_index],
                context_mask=context_mask[scene_index],
            )
            for scene_index in range(world_positions.size(0))
        ]
        features = {
            "grid": torch.stack([
                scene_features["grid"]
                for scene_features in per_scene
            ]),
            "agent_mask": torch.stack([
                scene_features["agent_mask"]
                for scene_features in per_scene
            ]),
        }
        return self.interaction_encoder(features)

    def _recurrent_step(
        self,
        relative_positions,
        world_positions,
        step_mask,
        context_mask,
        hidden,
        cell,
    ):
        """Apply one shared SocialLSTM recurrent update.

        Args:
            relative_positions: Agent-centered positions ``[B, N, 2]``.
            world_positions: Matching world positions ``[B, N, 2]`` used only
                for social-grid assignment.
            step_mask: Agents with a valid position at this timestep ``[B,N]``.
            context_mask: Agents allowed to contribute socially ``[B,N]``.
            hidden: Previous hidden states ``[B, N, H]``.
            cell: Previous cell states ``[B, N, H]``.

        Returns:
            Updated ``(hidden, cell)`` tensors with invalid slots unchanged.
        """
        batch_size, num_agents = relative_positions.shape[:2]
        social = self._social_embedding(
            world_positions=world_positions,
            hidden_states=hidden,
            agent_mask=step_mask,
            context_mask=context_mask & step_mask,
        )
        position = self.position_embedding(
            relative_positions.reshape(
                batch_size * num_agents,
                self.input_dim,
            )
        ).view(batch_size, num_agents, self.embedding_dim)
        recurrent_input = torch.cat([position, social], dim=-1)
        updated_hidden, updated_cell = self.recurrent_cell(
            recurrent_input.reshape(batch_size * num_agents, -1),
            (
                hidden.reshape(batch_size * num_agents, self.hidden_dim),
                cell.reshape(batch_size * num_agents, self.hidden_dim),
            ),
        )
        updated_hidden = updated_hidden.view(
            batch_size,
            num_agents,
            self.hidden_dim,
        )
        updated_cell = updated_cell.view(
            batch_size,
            num_agents,
            self.hidden_dim,
        )
        update = step_mask.unsqueeze(-1)
        return (
            torch.where(update, updated_hidden, hidden),
            torch.where(update, updated_cell, cell),
        )

    def _encode_observations(self, inputs):
        """Encode all valid observed positions recurrently.

        Args:
            inputs: Model-input dictionary containing relative observations,
                world anchors, observation masks, and agent/context masks.

        Returns:
            Tuple ``(hidden, cell)`` after the final observed timestep.
        """
        observations = inputs["obs_traj"]
        observation_mask = inputs["obs_mask"]
        anchors = inputs["last_position"]
        agent_mask = inputs["agent_mask"]
        context_mask = inputs["context_mask"]
        batch_size, num_agents = observations.shape[:2]
        hidden = observations.new_zeros(
            batch_size,
            num_agents,
            self.hidden_dim,
        )
        cell = torch.zeros_like(hidden)

        for timestep in range(observations.size(2)):
            relative = observations[:, :, timestep]
            step_mask = observation_mask[:, :, timestep] & agent_mask
            hidden, cell = self._recurrent_step(
                relative_positions=relative,
                world_positions=relative + anchors,
                step_mask=step_mask,
                context_mask=context_mask,
                hidden=hidden,
                cell=cell,
            )
        return hidden, cell

    def _decode_future(self, inputs, hidden, cell):
        """Decode future trajectory outputs with mean feedback.

        Args:
            inputs: Model-input dictionary with anchors, masks, optional future
                teacher-forcing positions, and prediction horizon.
            hidden: Encoded hidden states ``[B, N, H]``.
            cell: Encoded cell states ``[B, N, H]``.

        Returns:
            Raw point or bivariate-head outputs shaped
            ``[B, N, pred_len, output_dim]``. Available ground-truth futures
            are teacher-forced; otherwise each predicted mean is fed into the
            next recurrent step.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                "SocialLSTM pred_len must match its configured horizon."
            )
        anchors = inputs["last_position"]
        agent_mask = inputs["agent_mask"]
        context_mask = inputs["context_mask"]
        future_traj = inputs.get("future_traj")
        future_mask = inputs.get("future_mask")
        predictions = []

        for timestep in range(pred_len):
            raw_step = self.prediction_head(hidden)
            predictions.append(raw_step)
            mean_position = self.prediction_head.position(raw_step)
            next_relative = mean_position
            if (
                future_traj is not None
                and future_mask is not None
            ):
                teacher_mask = (
                    future_mask[:, :, timestep]
                    & agent_mask
                ).unsqueeze(-1)
                next_relative = torch.where(
                    teacher_mask,
                    future_traj[:, :, timestep],
                    mean_position,
                )

            if timestep + 1 == pred_len:
                continue
            hidden, cell = self._recurrent_step(
                relative_positions=next_relative,
                world_positions=next_relative + anchors,
                step_mask=agent_mask,
                context_mask=context_mask,
                hidden=hidden,
                cell=cell,
            )
        return torch.stack(predictions, dim=-2)

    def forward(self, inputs):
        """Predict future trajectory-head outputs.

        Args:
            inputs: Model-input dictionary produced by ``preprocess``.

        Returns:
            Raw point or bivariate-head outputs shaped
            ``[B, N, pred_len, output_dim]``.
        """
        if not isinstance(inputs, dict):
            raise TypeError("SocialLSTM.forward expects an input dictionary.")
        hidden, cell = self._encode_observations(inputs)
        return self._decode_future(
            inputs=inputs,
            hidden=hidden,
            cell=cell,
        )

    def postprocess(self, raw_output, model_input):
        """Translate predicted relative means to world coordinates.

        Translation changes only the first two mean channels. Log scales and
        correlations remain unchanged because covariance is translation
        invariant.

        Args:
            raw_output: Relative bivariate parameters ``[B, N, T, 5]``.
            model_input: Input dictionary containing world anchors.

        Returns:
            Bivariate parameters with world-frame mean channels.
        """
        means = self.prediction_head.position(raw_output)
        if self.postprocessor is not None:
            means = self.postprocessor.process(
                {"pred_traj": means},
                model_input["last_position"],
            )["pred_traj"]
        output = raw_output.clone()
        output[..., :2] = means
        return output

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move model inputs to a device.

        Args:
            value: Tensor or nested dictionary, list, or tuple.
            device: Destination PyTorch device.

        Returns:
            The same structure with every tensor moved to ``device``.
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
            return tuple(
                cls._move_to_device(item, device)
                for item in value
            )
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict one loader-selected scene using autoregressive means.

        Args:
            sample: Scene dictionary containing an ``objects`` list.

        Returns:
            Public prediction dictionary with mean world trajectories shaped
            ``[1, N, 1, pred_len, 2]``, unit mode probabilities shaped
            ``[1, N, 1]``, and ``None`` covariance.
        """
        if not isinstance(sample, dict):
            raise TypeError("SocialLSTM.predict expects one scene dictionary.")
        batch = {
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        }
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = self._move_to_device(
            model_batch["input"],
            device,
        )
        # Ground-truth futures are available in benchmark test samples. They
        # must not enter autoregressive prediction: without these keys,
        # forward() feeds each predicted mean into the next step.
        model_input.pop("future_traj", None)
        model_input.pop("future_mask", None)
        was_training = self.training
        self.eval()
        relative_distribution = self.forward(model_input)
        world_distribution = self.postprocess(
            relative_distribution,
            model_input,
        )
        self.train(was_training)

        trajectories = self.prediction_head.position(
            world_distribution
        ).unsqueeze(-3)
        probabilities = torch.ones(
            trajectories.shape[:-2],
            dtype=trajectories.dtype,
            device=trajectories.device,
        )
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": None,
        }
