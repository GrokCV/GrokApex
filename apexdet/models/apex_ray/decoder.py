"""Apex–Ray decoder and per-layer geometry feedback (Figure 3b)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ApexRayDecoderState:
    """Forward-local geometry state for every native decoder layer."""

    hbb_free = True

    def __init__(self, owner, apex, rays):
        # Keep the callback forward-local; registering the wrapper as a child
        # module would create a module cycle through base_model.decoder.
        object.__setattr__(self, "_owner", owner)
        self.layer_outputs: list[dict[str, torch.Tensor]] = []
        self.previous_apex = apex.detach()
        self.previous_rays = rays.detach()
        self.initial_apex = self.previous_apex
        self.initial_rays = self.previous_rays
        # Evaluation is a separate numeric path from successful training
        # updates.  Its FP16 QK product can overflow on otherwise finite raw
        # weights.  This fixed precision rule never retries or changes scores.
        self.inference_float32_self_attention = (
            not owner.training or bool(getattr(owner, "_native_validation_numeric_eval", False))
        )

    @staticmethod
    def _dn_count(dn_meta, query_count: int) -> int:
        if dn_meta is None:
            return 0
        raise RuntimeError("apex_ray has DN disabled and cannot receive dn_meta")

    def _conditioning_geometry(self):
        # E4 freezes the conditioning state only. Regression references still
        # follow each decoded apex, independently of this sampling/PE state.
        if self._owner.ablation == "static_feedback":
            return self.initial_apex, self.initial_rays
        return self.previous_apex, self.previous_rays

    def query_position(self, *, layer_index, hbb_position, dn_meta):
        del dn_meta, hbb_position
        apex, rays = self._conditioning_geometry()
        if self._owner.ablation == "apex_only" and layer_index == 0:
            # Same seven-input MLP, with all five arm moments masked to zero.
            rays = torch.zeros_like(rays)
        position = self._owner.apex_ray_position_embedding.forward_from_geometry(
            apex.detach(), rays.detach()
        ).clamp(min=-10, max=10)
        return position

    def skip_regular_hbb_locations(self, layer_index, query_count, dn_meta):
        del layer_index, query_count, dn_meta
        return True

    def geometry_for_layer(
        self,
        *,
        layer_index,
        query,
        sampling_offsets,
        attention_logits,
        reference_points,
        canvas_size,
        spatial_shapes,
        dn_meta,
        sampler,
    ):
        del reference_points, dn_meta
        if sampler is None:
            raise RuntimeError("apex_ray layer has no bound geometry sampler")
        apex, rays = self._conditioning_geometry()
        point_sampling = self._owner.ablation == "apex_point" or (
            self._owner.ablation == "apex_only" and layer_index == 0
        )
        sampler_mode = "v"
        sampling_rays = None if point_sampling else rays.detach()
        if self._owner.ablation == "fixed_direction_point":
            # V1 uses the sampler's existing fixed per-head directions. This
            # changes only the directions used by RCGA sampling and its shared
            # conditioner; V PE continues to encode the live predicted V, and
            # slot layout, tanh residuals, logits and softmax stay identical.
            sampler_mode = "point"
            sampling_rays = None
        result = sampler(
            query,
            apex=apex.detach(),
            rays=sampling_rays,
            canvas_size=canvas_size,
            spatial_shapes=spatial_shapes,
            mode="apex_point" if point_sampling else sampler_mode,
            alpha=1.0,
            legacy_offsets=sampling_offsets,
            legacy_logits=attention_logits,
            compute_weights=False,
        )
        return 0, query.shape[1], result.locations, result.logits

    def after_decoder_layer(self, *, layer_index, state, reference, dn_meta):
        del dn_meta
        if reference.ndim == 4:
            reference = reference[:, :, 0, :]
        decoded = self._owner._decode_apex_ray(
            layer_index,
            state,
            reference,
            apex_reference=self.previous_apex.detach(),
        )
        decoded.update(self._owner._decode_wake_obb(layer_index, state))
        self.layer_outputs.append(decoded)
        self.previous_apex = decoded["pred_apex"].detach()
        self.previous_rays = decoded["pred_rays"].detach()


class ApexRayDecoder(nn.Module):
    """A decoder-only view of a stock DFINETransformer without HBB branches."""

    def __init__(self, stock_transformer, owner):
        super().__init__()
        self.input_proj = stock_transformer.input_proj
        self.enc_output = stock_transformer.enc_output
        self.layers = stock_transformer.decoder.layers
        self.dec_score_head = stock_transformer.dec_score_head
        self.feat_strides = tuple(stock_transformer.feat_strides)
        self.num_levels = int(stock_transformer.num_levels)
        self.num_head = int(stock_transformer.decoder.num_head)
        self.num_layers = int(stock_transformer.decoder.num_layers)
        self.eval_idx = int(stock_transformer.eval_idx)
        self.aux_loss = bool(stock_transformer.aux_loss)
        # Native decoding never constructs denoising queries, but expose the
        # explicit zero-valued contract used by validation/training adapters.
        # This is metadata only and is not part of the checkpoint state.
        self.num_denoising = 0
        object.__setattr__(self, "_owner", owner)

    def _get_encoder_input(self, feats):
        projected = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        if self.num_levels > len(projected):
            for i in range(len(projected), self.num_levels):
                source = feats[-1] if i == len(projected) else projected[-1]
                projected.append(self.input_proj[i](source))
        flattened, shapes = [], []
        for feat in projected:
            _, _, height, width = feat.shape
            flattened.append(feat.flatten(2).permute(0, 2, 1))
            shapes.append([height, width])
        return torch.cat(flattened, dim=1), shapes

    def _value(self, memory, spatial_shapes):
        value = memory.reshape(memory.shape[0], memory.shape[1], self.num_head, -1)
        split_shape = [height * width for height, width in spatial_shapes]
        return value.permute(0, 2, 3, 1).split(split_shape, dim=-1)

    def forward(self, feats, candidates, canvas_size):
        memory, spatial_shapes = self._get_encoder_input(feats)
        value = self._value(memory, spatial_shapes)
        output = candidates["query"]
        apex = candidates["apex"].detach()
        rays = candidates["rays"].detach()
        reference = apex.unsqueeze(2).expand(-1, -1, self.num_levels, -1)
        feedback = ApexRayDecoderState(self._owner, apex, rays)
        logits_by_layer, decoded_by_layer = [], []
        for layer_index, layer in enumerate(self.layers):
            position = feedback.query_position(
                layer_index=layer_index, hbb_position=reference, dn_meta=None
            )
            output = layer(
                output,
                reference,
                value,
                spatial_shapes,
                query_pos_embed=position,
                apex_ray_context=feedback,
                layer_index=layer_index,
                canvas_size=canvas_size,
                dn_meta=None,
            )
            feedback.after_decoder_layer(
                layer_index=layer_index, state=output, reference=reference, dn_meta=None
            )
            decoded = feedback.layer_outputs[-1]
            layer_logits = self.dec_score_head[layer_index](output)
            if self.training or layer_index == self.eval_idx:
                logits_by_layer.append(layer_logits)
                decoded_by_layer.append(decoded)
            reference = decoded["pred_apex"].detach().unsqueeze(2).expand(
                -1, -1, self.num_levels, -1
            )
            if not self.training and layer_index == self.eval_idx:
                break

        if not decoded_by_layer:
            raise RuntimeError("apex_ray decoder produced no outputs")
        final = decoded_by_layer[-1].copy()
        final["pred_logits"] = logits_by_layer[-1]
        if self.training and self.aux_loss:
            final["aux_outputs"] = [
                {**decoded, "pred_logits": logits}
                for decoded, logits in zip(decoded_by_layer[:-1], logits_by_layer[:-1])
            ]
        return final


__all__ = ["ApexRayDecoderState", "ApexRayDecoder"]
