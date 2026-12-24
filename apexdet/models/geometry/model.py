"""Sidecar V-head wrapper around stock D-FINE."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...core import register
from .geometry import inverse_sigmoid, safe_normalize


class PredictionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, layers: int = 3):
        super().__init__()
        modules = []
        for index in range(layers):
            in_dim = input_dim if index == 0 else hidden_dim
            out_dim = output_dim if index == layers - 1 else hidden_dim
            modules.append(nn.Linear(in_dim, out_dim))
            if index != layers - 1:
                modules.append(nn.ReLU())
        self.net = nn.Sequential(*modules)

    @property
    def final(self) -> nn.Linear:
        return next(module for module in reversed(self.net) if isinstance(module, nn.Linear))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


@register()
class AuxiliaryGeometryHead(nn.Module):
    """Read decoder states without changing stock D-FINE reference updates."""

    __inject__ = ["base_model"]

    def __init__(self, base_model: nn.Module, hidden_dim: int = 256, eps: float = 1e-6):
        super().__init__()
        self.base_model = base_model
        self.eps = eps
        layers = self.base_model.decoder.decoder.layers
        layer_dims = [int(layer.norm3.normalized_shape[0]) for layer in layers]
        self.apex_heads = nn.ModuleList(
            [PredictionMLP(dim, dim, 2, 3) for dim in layer_dims]
        )
        self.ray_heads = nn.ModuleList(
            [PredictionMLP(dim, dim, 4, 3) for dim in layer_dims]
        )
        for apex_head in self.apex_heads:
            nn.init.zeros_(apex_head.final.weight)
            nn.init.zeros_(apex_head.final.bias)
        for ray_head in self.ray_heads:
            nn.init.normal_(ray_head.final.weight, mean=0.0, std=0.01)
            nn.init.normal_(ray_head.final.bias, mean=0.0, std=0.01)

    @staticmethod
    def _regular_queries(tensor: torch.Tensor, outputs: dict) -> torch.Tensor:
        dn_meta = outputs.get("dn_meta")
        if dn_meta is not None:
            dn_count = int(dn_meta["dn_num_split"][0])
            return tensor[:, dn_count:]
        return tensor

    def _decode_apex_ray(self, layer_index: int, state: torch.Tensor, reference: torch.Tensor) -> dict:
        delta_apex = self.apex_heads[layer_index](state)
        apex = torch.sigmoid(inverse_sigmoid(reference[..., :2]) + delta_apex)
        raw_rays = self.ray_heads[layer_index](state).reshape(*state.shape[:2], 2, 2)
        rays = safe_normalize(raw_rays, self.eps)
        return {
            "pred_apex": apex,
            "pred_rays": rays,
            "v_ref_centers": reference[..., :2],
        }

    def forward(self, inputs: torch.Tensor, targets=None) -> dict:
        layers = self.base_model.decoder.decoder.layers
        captured_states: list[torch.Tensor | None] = [None] * len(layers)
        captured_refs: list[torch.Tensor | None] = [None] * len(layers)
        hook_handles = []

        # Hooks are intentionally scoped to one forward. Permanent closures that
        # capture wrapper ``self`` are unsafe under copy.deepcopy/ModelEMA because
        # copied decoder modules retain callbacks pointing at the original wrapper.
        for index, layer in enumerate(layers):
            def capture_reference(_module, layer_inputs, layer_index=index):
                captured_refs[layer_index] = layer_inputs[1].squeeze(2)

            def capture_state(_module, _layer_inputs, layer_output, layer_index=index):
                captured_states[layer_index] = layer_output

            hook_handles.append(layer.register_forward_pre_hook(capture_reference))
            hook_handles.append(layer.register_forward_hook(capture_state))
        try:
            outputs = self.base_model(inputs, targets)
        finally:
            for handle in hook_handles:
                handle.remove()

        decoded = []
        for index, (state, reference) in enumerate(
            zip(captured_states, captured_refs)
        ):
            if state is None or reference is None:
                continue
            state = self._regular_queries(state, outputs)
            reference = self._regular_queries(reference, outputs)
            decoded.append(self._decode_apex_ray(index, state, reference))
        if not decoded:
            raise RuntimeError("no D-FINE decoder states were captured for V-head")
        if decoded[-1]["pred_apex"].shape[:2] != outputs["pred_logits"].shape[:2]:
            raise RuntimeError("V-head query count does not match stock D-FINE outputs")
        outputs.update(decoded[-1])
        if self.training and "aux_outputs" in outputs:
            if len(outputs["aux_outputs"]) != len(decoded) - 1:
                raise RuntimeError("V-head auxiliary layer count mismatch")
            for auxiliary, v_output in zip(outputs["aux_outputs"], decoded[:-1]):
                auxiliary.update(v_output)
        return outputs

    def deploy(self):
        self.eval()
        self.base_model.deploy()
        return self
