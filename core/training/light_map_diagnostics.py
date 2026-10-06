"""Optional detached measurements from the ordinary LightMap training pass."""

import json
import math
from pathlib import Path

import torch

from core.models.neural.lstm.light_map_temporal_lstm import LightMapTemporalLSTM


def _rms(values):
    if not values.numel():
        return None
    value = values.detach().float().square().mean().sqrt().item()
    return value if math.isfinite(value) else None


def _grad_norm(parameters):
    squares = [p.grad.detach().float().square().sum().item()
               for p in parameters if p.grad is not None]
    value = math.sqrt(sum(squares)) if squares else None
    return value if value is None or math.isfinite(value) else None


class LightMapDiagnostics:
    """Log first 3 and every N optimizer updates, without an extra backward.

    Activation and tensor-gradient measurements select agents with usable
    routes. Parameter norms include the whole batch and are measured just
    before the optimizer step (after any trainer gradient clipping).
    """

    def __init__(self, model, optimizer, save_dir, every):
        if not isinstance(model, LightMapTemporalLSTM):
            raise ValueError("LightMap diagnostics require the light_map_temporal_lstm model.")
        if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW,
                                   torch.optim.SGD, torch.optim.RMSprop):
            raise ValueError("LightMap diagnostics require Adam, AdamW, SGD, or RMSprop.")
        if every <= 0:
            raise ValueError("LightMap diagnostics cadence must be positive.")
        self.model, self.optimizer = model, optimizer
        self.path = Path(save_dir) / "fusion_diagnostics.jsonl"
        self.every, self.step = int(every), 0
        self.handles, self.tensor_handles = [], []
        self.record = self.active = self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a", encoding="utf-8")
        try:
            self._write({
                "type": "metadata", "model": type(self.model).__name__,
                "route_pooling": "uniform",
                "optimizer": type(self.optimizer).__name__, "every": self.every,
                "first_updates": 3, "step_origin": "1-based within this fit",
                "activation_scope": "valid map-eligible agents with usable routes",
                "tensor_gradient_scope": "active agents, ordinary batch loss backward",
                "parameter_gradient_scope": "whole batch, pre-step, after trainer clipping",
                "decoder": getattr(
                    self.model, "decoder_description", "direct complete-horizon MLP",
                ),
            })
            self.handles.append(self.model.register_forward_pre_hook(
                self._begin, with_kwargs=True,
            ))
            self.handles.append(self.model.route_fusion.register_forward_hook(self._fusion))
            self.handles.append(self.model.route_fusion_norm.register_forward_hook(self._normalized))
            self.handles.append(self.model.point_query.register_forward_pre_hook(self._queries))
            self.handles.append(self.model.decoder.register_forward_pre_hook(self._decoder))
            self.handles.append(self.optimizer.register_step_pre_hook(self._before_step))
            print(f"[train] fusion diagnostics={self.path}", flush=True)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exception):
        for handle in self.handles + self.tensor_handles:
            handle.remove()
        self.handles.clear()
        self.tensor_handles.clear()
        self.record = self.active = None
        if self.stream is not None:
            self.stream.close()

    def _write(self, record):
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.stream.flush()

    def _begin(self, model, args, kwargs):
        self.record = self.active = None
        for handle in self.tensor_handles:
            handle.remove()
        self.tensor_handles.clear()
        if not model.training or not torch.is_grad_enabled():
            return
        step = self.step + 1
        if step > 3 and step % self.every:
            return
        inputs = args[0] if args else kwargs["inputs"]
        features = inputs["map_features"]
        self.active = (inputs["agent_mask"].bool()
                       & features["route_follow_mask"].bool()
                       & features["route_mask"].bool().any(dim=-1)).detach()
        self.record = {
            "type": "update", "step": step,
            "mapped_agent_count": self.active.sum().item(),
            "alpha": model.route_fusion_scale_logit.detach().sigmoid().item(),
            "active_rms": {},
            "active_tensor_gradient_rms": {"decoder_input": None, "future_queries": None},
        }

    def _fusion(self, _module, args, output):
        if self.record is None:
            return
        values = args[0].detach()[self.active]
        scales = self.record["active_rms"]
        scales["motion_queries"] = _rms(values[..., :self.model.hidden_dim])
        scales["map_context"] = _rms(values[..., self.model.hidden_dim:])
        scales["raw_fusion"] = _rms(output.detach()[self.active])

    def _normalized(self, _module, _args, output):
        if self.record is not None:
            value = _rms(output.detach()[self.active])
            self.record["active_rms"]["normalized_fusion"] = value
            self.record["active_rms"]["scaled_update"] = (
                None if value is None else self.record["alpha"] * value
            )

    def _gradient(self, tensor, name, active):
        if tensor.requires_grad and self.record["mapped_agent_count"]:
            record = self.record

            def capture(gradient):
                record["active_tensor_gradient_rms"][name] = _rms(gradient.detach()[active])

            self.tensor_handles.append(tensor.register_hook(capture))

    def _queries(self, _module, args):
        if self.record is not None:
            self._gradient(args[0], "future_queries", self.active)

    @torch.no_grad()
    def _decoder(self, _decoder, args):
        if self.record is None:
            return
        decoder_input = args[0]
        self.record["active_rms"]["decoder_input"] = _rms(
            decoder_input.detach()[self.active]
        )
        self._gradient(decoder_input, "decoder_input", self.active)

    def _before_step(self, _optimizer, _args, _kwargs):
        self.step += 1
        if self.record is not None:
            groups = {
                "map_encoder": list(self.model.map_encoder.parameters()),
                "motion_encoder": (
                    list(self.model.trajectory_encoder.parameters())
                    + list(self.model.motion_projection.parameters())
                ),
                "point_attention": [
                    parameter
                    for name in (
                        "point_query", "point_key", "point_value", "point_output",
                    )
                    for parameter in getattr(self.model, name).parameters()
                ],
                "fusion": (
                    list(self.model.route_fusion.parameters())
                    + [self.model.route_fusion_scale_logit]
                ),
                "decoder": list(self.model.decoder.parameters()),
                "head": list(self.model.prediction_head.parameters()),
            }
            if self.model.confidence_head is not None:
                groups["confidence_head"] = list(
                    self.model.confidence_head.parameters()
                )
            self.record["whole_batch_parameter_gradient_l2"] = {
                name: _grad_norm(parameters) for name, parameters in groups.items()
            }
            self._write(self.record)
        self.record = self.active = None
        for handle in self.tensor_handles:
            handle.remove()
        self.tensor_handles.clear()
