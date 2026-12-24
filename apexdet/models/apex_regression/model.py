"""Sidecar D-FINE V-head with distributional apex residuals."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...core import register
from ..geometry.geometry import inverse_sigmoid, safe_normalize
from ..geometry.model import PredictionMLP
from .distribution import distribution_integral, make_apex_bin_centers


@register()
class DistributionalApexRegressor(nn.Module):
    """Replace only v0's direct apex MLP output with fixed-bin x/y logits."""

    __inject__ = ["base_model"]

    def __init__(
        self,
        base_model: nn.Module,
        hidden_dim: int = 256,
        eps: float = 1e-6,
        apex_bins: int = 33,
        apex_support_radius: float | list[float] | tuple[float, ...] = 10.5,
        apex_bin_gamma: float = 2.0,
        apex_ref_mode: str = "hbb_center",
    ):
        super().__init__()
        del hidden_dim  # layer dimensions are read from the stock decoder
        self.base_model = base_model
        self.eps = eps
        self.apex_bins = int(apex_bins)
        self.apex_bin_gamma = float(apex_bin_gamma)
        if apex_ref_mode not in {"hbb_center", "prev_apex"}:
            raise ValueError("apex_ref_mode must be 'hbb_center' or 'prev_apex'")
        self.apex_ref_mode = apex_ref_mode
        layers = self.base_model.decoder.decoder.layers
        if isinstance(apex_support_radius, (list, tuple)):
            radii = tuple(float(value) for value in apex_support_radius)
            if len(radii) != len(layers):
                raise ValueError(
                    "apex_support_radius list must have one value per decoder layer"
                )
        else:
            radii = tuple(float(apex_support_radius) for _ in layers)
        if any(value <= 0 or not torch.isfinite(torch.tensor(value)) for value in radii):
            raise ValueError("apex_support_radius values must be finite and positive")
        self._apex_support_radii = radii
        self.register_buffer(
            "apex_support_radius",
            torch.tensor(radii[0], dtype=torch.float32),
        )
        self.register_buffer(
            "apex_bin_centers",
            make_apex_bin_centers(
                bins=self.apex_bins,
                radius=radii[0],
                gamma=self.apex_bin_gamma,
            ),
        )
        if isinstance(apex_support_radius, (list, tuple)):
            self.register_buffer(
                "apex_support_radii",
                torch.tensor(radii, dtype=torch.float32),
            )
            self.register_buffer(
                "apex_bin_centers_by_layer",
                torch.stack(
                    [
                        make_apex_bin_centers(
                            bins=self.apex_bins,
                            radius=radius,
                            gamma=self.apex_bin_gamma,
                        )
                        for radius in radii
                    ]
                ),
            )
        layer_dims = [int(layer.norm3.normalized_shape[0]) for layer in layers]
        self.apex_dist_heads = nn.ModuleList(
            [PredictionMLP(dim, dim, 2 * self.apex_bins, 3) for dim in layer_dims]
        )
        self.ray_heads = nn.ModuleList(
            [PredictionMLP(dim, dim, 4, 3) for dim in layer_dims]
        )
        for apex_head in self.apex_dist_heads:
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

    def _decode_apex_ray(
        self,
        layer_index: int,
        state: torch.Tensor,
        reference: torch.Tensor,
        apex_reference: torch.Tensor | None = None,
    ) -> dict:
        logits = self.apex_dist_heads[layer_index](state).reshape(
            *state.shape[:2], 2, self.apex_bins
        )
        if hasattr(self, "apex_bin_centers_by_layer"):
            centers = self.apex_bin_centers_by_layer[layer_index]
        else:
            centers = self.apex_bin_centers
        delta_apex = distribution_integral(logits, centers)
        if apex_reference is None:
            apex_reference = reference[..., :2]
        if apex_reference.shape != state.shape[:2] + (2,):
            raise ValueError("apex_reference must have shape [B, N, 2]")
        apex_reference = apex_reference.to(dtype=delta_apex.dtype)
        apex = torch.sigmoid(inverse_sigmoid(apex_reference.float()) + delta_apex)
        raw_rays = self.ray_heads[layer_index](state).reshape(
            *state.shape[:2], 2, 2
        )
        rays = safe_normalize(raw_rays, self.eps)
        return {
            "pred_apex_dist_logits": logits,
            "pred_apex": apex,
            "pred_rays": rays,
            "v_ref_centers": apex_reference,
        }

    def forward(self, inputs: torch.Tensor, targets=None) -> dict:
        layers = self.base_model.decoder.decoder.layers
        captured_states: list[torch.Tensor | None] = [None] * len(layers)
        captured_refs: list[torch.Tensor | None] = [None] * len(layers)
        hook_handles = []
        for index, layer in enumerate(layers):
            def capture_reference(_module, layer_inputs, layer_index=index):
                captured_refs[layer_index] = layer_inputs[1].squeeze(2)

            def capture_state(
                _module, _layer_inputs, layer_output, layer_index=index
            ):
                captured_states[layer_index] = layer_output

            hook_handles.append(layer.register_forward_pre_hook(capture_reference))
            hook_handles.append(layer.register_forward_hook(capture_state))
        try:
            outputs = self.base_model(inputs, targets)
        finally:
            for handle in hook_handles:
                handle.remove()

        decoded = []
        previous_apex = None
        for index, (state, reference) in enumerate(
            zip(captured_states, captured_refs)
        ):
            if state is None or reference is None:
                continue
            apex_reference = None
            if self.apex_ref_mode == "prev_apex" and previous_apex is not None:
                apex_reference = previous_apex.detach()
            layer_output = self._decode_apex_ray(
                index,
                self._regular_queries(state, outputs),
                self._regular_queries(reference, outputs),
                apex_reference=apex_reference,
            )
            decoded.append(layer_output)
            previous_apex = layer_output["pred_apex"]
        if not decoded:
            raise RuntimeError("no D-FINE decoder states were captured for Apex-DR")
        if decoded[-1]["pred_apex"].shape[:2] != outputs["pred_logits"].shape[:2]:
            raise RuntimeError("Apex-DR query count does not match stock outputs")
        outputs.update(decoded[-1])
        if self.training and "aux_outputs" in outputs:
            if len(outputs["aux_outputs"]) != len(decoded) - 1:
                raise RuntimeError("Apex-DR auxiliary layer count mismatch")
            for auxiliary, v_output in zip(outputs["aux_outputs"], decoded[:-1]):
                auxiliary.update(v_output)
        return outputs

    def deploy(self):
        self.eval()
        self.base_model.deploy()
        return self

    def load_compatible_state_dict(self, state_dict: dict, source: str = "apex_dr"):
        """Load an Apex-DR or stock state with an explicit key contract."""
        if source not in {"apex_dr", "stock"}:
            raise ValueError("source must be 'apex_dr' or 'stock'")
        if source == "stock" and not any(
            key.startswith("base_model.") for key in state_dict
        ):
            state_dict = {f"base_model.{key}": value for key, value in state_dict.items()}
        expected = self.state_dict()
        missing = sorted(set(expected) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(expected))
        allowed_missing = set()
        if source == "stock":
            allowed_missing.update(
                key for key in missing if key.startswith(("apex_dist_heads.", "ray_heads."))
            )
            allowed_missing.update(
                key for key in missing if key in {"apex_support_radius", "apex_bin_centers"}
            )
        disallowed_missing = [key for key in missing if key not in allowed_missing]
        if disallowed_missing or unexpected:
            raise RuntimeError(
                "Apex-DR checkpoint mismatch: "
                f"missing={disallowed_missing}, unexpected={unexpected}"
            )
        for key, value in state_dict.items():
            if key in expected and tuple(value.shape) != tuple(expected[key].shape):
                raise RuntimeError(
                    "Apex-DR checkpoint shape mismatch for "
                    f"{key}: source={tuple(value.shape)} destination={tuple(expected[key].shape)}"
                )
        result = self.load_state_dict(state_dict, strict=False)
        if result.unexpected_keys or not set(result.missing_keys).issubset(set(missing)):
            raise RuntimeError(
                "Apex-DR checkpoint load returned keys outside the explicit allowlist"
            )
        self.last_checkpoint_load_report = {
            "source": source,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "dropped_keys": [],
            "mapped_keys": len(state_dict),
        }
        return result
