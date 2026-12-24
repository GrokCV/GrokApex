"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import torch.nn as nn

from ...core import register

__all__ = [
    "DFINE",
]


@register()
class DFINE(nn.Module):
    __inject__ = [
        "backbone",
        "encoder",
        "decoder",
    ]

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder

    def forward(self, x, targets=None, apex_ray_context=None):
        canvas_size = (x.shape[-1], x.shape[-2]) if apex_ray_context is not None else None
        x = self.backbone(x)
        x = self.encoder(x)
        if apex_ray_context is None:
            x = self.decoder(x, targets)
        else:
            x = self.decoder(
                x,
                targets,
                apex_ray_context=apex_ray_context,
                canvas_size=canvas_size,
            )

        return x

    def deploy(
        self,
    ):
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy"):
                m.convert_to_deploy()
        return self
