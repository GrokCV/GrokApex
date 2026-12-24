"""Utilities shared by the formal training and validation loops."""
import contextlib
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def autocast_for(device, dtype):
    if dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def freeze_backbone_encoder(model):
    frozen = 0
    frozen_bn = 0
    for name in ("backbone", "encoder"):
        module = model.base_model.__getattr__(name)
        module.requires_grad_(False)
        module.eval()
        frozen += sum(parameter.numel() for parameter in module.parameters())
        frozen_bn += sum(
            1 for child in module.modules()
            if isinstance(child, torch.nn.modules.batchnorm._BatchNorm) and not child.training
        )
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "frozen": frozen, "trainable": trainable, "frozen_bn_eval": frozen_bn}


def keep_frozen_modules_eval(model):
    model.base_model.backbone.eval()
    model.base_model.encoder.eval()


def finite_grad_stats(model):
    finite = True
    total = 0.0
    conditioner = 0.0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().float()
        finite = finite and bool(torch.isfinite(value).all())
        amount = float(value.abs().sum())
        total += amount
        if ".rcga.ray_conditioner." in name:
            conditioner += amount
    return finite, total, conditioner


def parameter_snapshot(model):
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def parameter_delta(model, before):
    return sum(
        float((parameter.detach() - before[name]).float().abs().sum())
        for name, parameter in model.named_parameters()
        if name in before
    )


def finite_tree(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value.detach()).all())
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_tree(item) for item in value)
    return True


def optimizer_state_finite(optimizer):
    return all(
        not torch.is_tensor(value) or bool(torch.isfinite(value).all())
        for state in optimizer.state.values()
        for value in state.values()
    )
