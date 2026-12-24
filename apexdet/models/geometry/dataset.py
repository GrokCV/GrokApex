"""COCO V-head v0 dataset and geometry-aware transforms.

The custom annotation fields are deliberately kept outside the stock COCO
dataset implementation so the HBB data path remains untouched.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F
from PIL import Image

from ...core import GLOBAL_CONFIG, register
from ..geometry.geometry import safe_normalize
from ...data.dataset.coco_dataset import CocoDetection


def _image_size(image) -> tuple[int, int]:
    """Return image width and height for PIL images or CHW tensors."""
    if isinstance(image, Image.Image):
        return image.size
    height, width = image.shape[-2:]
    return int(width), int(height)


def _unpack(sample):
    if not isinstance(sample, (tuple, list)) or len(sample) < 2:
        raise TypeError("V transforms expect (image, target[, dataset])")
    image, target = sample[0], sample[1]
    dataset = sample[2] if len(sample) > 2 else None
    return image, target, dataset


def _pack(image, target, dataset):
    return (image, target, dataset) if dataset is not None else (image, target)


def _left_multiply_affine(target: dict, affine: torch.Tensor) -> None:
    previous = target.get("v_affine")
    if previous is None:
        previous = torch.eye(3, dtype=torch.float32)
    target["v_affine"] = affine.to(previous) @ previous


def _filter_instances(target: dict, keep: torch.Tensor) -> None:
    count = int(keep.numel())
    for key in (
        "boxes", "labels", "area", "iscrowd", "apex", "rays", "v_valid", "ray_valid",
        "wake_obb", "wake_obb_corners", "wake_obb_valid",
    ):
        value = target.get(key)
        if isinstance(value, torch.Tensor) and value.ndim > 0 and len(value) == count:
            target[key] = value[keep]


def _autocast_disabled(tensor: torch.Tensor):
    """Keep annotation geometry in FP32 when a caller has AMP enabled."""
    device_type = tensor.device.type
    if device_type in {"cpu", "cuda"}:
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def _obb_corners_from_params(obb: torch.Tensor) -> torch.Tensor:
    """Convert ``cx, cy, w, h, theta`` rows to four clockwise corners."""
    obb = obb.float()
    with _autocast_disabled(obb):
        center, size, theta = obb[..., :2], obb[..., 2:4], obb[..., 4]
        half = size / 2
        local = torch.stack(
            (
                torch.stack((-half[..., 0], -half[..., 1]), dim=-1),
                torch.stack((half[..., 0], -half[..., 1]), dim=-1),
                torch.stack((half[..., 0], half[..., 1]), dim=-1),
                torch.stack((-half[..., 0], half[..., 1]), dim=-1),
            ), dim=-2,
        )
        cosine, sine = theta.cos(), theta.sin()
        rotation = torch.stack(
            (torch.stack((cosine, -sine), dim=-1), torch.stack((sine, cosine), dim=-1)), dim=-2
        )
        return local @ rotation.transpose(-1, -2) + center.unsqueeze(-2)


def _obb_from_corners(corners: torch.Tensor) -> torch.Tensor:
    """Fit minimum-area rectangles and canonicalize angle modulo pi.

    The candidate edge method is exact for the transformed rectangle and avoids
    an OpenCV dependency.  Corners remain the source of truth until conversion.
    """
    corners = corners.float()
    if corners.numel() == 0:
        return corners.new_empty((0, 5))
    rows = []
    with _autocast_disabled(corners):
        for points in corners.reshape(-1, 4, 2):
            edges = points.roll(-1, 0) - points
            angles = torch.atan2(edges[:, 1], edges[:, 0])
            candidates = torch.remainder(angles, math.pi)
            values = []
            for angle in candidates:
                cosine, sine = torch.cos(angle), torch.sin(angle)
                # Rotate points by -angle, so x/y bounds define that candidate.
                rotated_x = points[:, 0] * cosine + points[:, 1] * sine
                rotated_y = -points[:, 0] * sine + points[:, 1] * cosine
                min_x, max_x = rotated_x.min(), rotated_x.max()
                min_y, max_y = rotated_y.min(), rotated_y.max()
                values.append((max_x - min_x) * (max_y - min_y))
            best = int(torch.argmin(torch.stack(values)))
            angle = candidates[best]
            cosine, sine = torch.cos(angle), torch.sin(angle)
            rotated_x = points[:, 0] * cosine + points[:, 1] * sine
            rotated_y = -points[:, 0] * sine + points[:, 1] * cosine
            min_x, max_x = rotated_x.min(), rotated_x.max()
            min_y, max_y = rotated_y.min(), rotated_y.max()
            width, height = max_x - min_x, max_y - min_y
            center_x, center_y = (min_x + max_x) / 2, (min_y + max_y) / 2
            center = torch.stack((center_x * cosine - center_y * sine,
                                  center_x * sine + center_y * cosine))
            if width < height:
                width, height = height, width
                angle = torch.remainder(angle + math.pi / 2, math.pi)
            else:
                angle = torch.remainder(angle, math.pi)
            rows.append(torch.stack((center[0], center[1], width, height, angle)))
    return torch.stack(rows).reshape(corners.shape[:-2] + (5,))


def _sync_wake_obb(target: dict) -> None:
    """Re-fit OBB parameters from transformed corners when present."""
    corners = target.get("wake_obb_corners")
    if isinstance(corners, torch.Tensor):
        target["wake_obb"] = _obb_from_corners(corners)


def _transform_wake_obb_corners(target: dict, transform) -> None:
    corners = target.get("wake_obb_corners")
    if not isinstance(corners, torch.Tensor):
        return
    with _autocast_disabled(corners):
        target["wake_obb_corners"] = transform(corners.float())
    _sync_wake_obb(target)


@register()
class WakeShipDetection(CocoDetection):
    """COCO HBB dataset with aligned apex and directed-arm tensors."""

    def __init__(
        self,
        *args,
        apex_ray=False,
        enable_wake_obb=False,
        wake_obb_annotations=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.apex_ray = bool(apex_ray)
        self.enable_wake_obb = bool(enable_wake_obb or wake_obb_annotations)
        self.wake_obb_annotations = wake_obb_annotations
        self._wake_obb_by_id = {}
        if wake_obb_annotations:
            payload = json.loads(Path(wake_obb_annotations).read_text(encoding="utf-8"))
            rows = payload.get("annotations", payload) if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError("wake_obb_annotations must contain an annotations list")
            self._wake_obb_by_id = {int(row["id"]): row for row in rows if "id" in row}

    def load_item(self, idx):
        image_id = self.ids[idx]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.img_folder, image_info["file_name"])
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        if (int(image_info["width"]), int(image_info["height"])) != (width, height):
            raise ValueError(
                f"COCO/image size mismatch for {image_path}: "
                f"json={(image_info['width'], image_info['height'])}, actual={(width, height)}"
            )

        annotation_ids = self.coco.getAnnIds(imgIds=[image_id])
        annotations = [
            obj for obj in self.coco.loadAnns(annotation_ids)
            if obj.get("iscrowd", 0) == 0
        ]
        wake_obb_by_id = getattr(self, "_wake_obb_by_id", {})
        enable_wake_obb = getattr(self, "enable_wake_obb", False)
        if wake_obb_by_id:
            annotations = [
                {
                    **obj,
                    **{
                        key: value
                        for key, value in wake_obb_by_id.get(int(obj.get("id", -1)), {}).items()
                        if key.startswith("wake_obb")
                    },
                }
                for obj in annotations
            ]
        boxes = None
        if not self.apex_ray:
            boxes = torch.as_tensor([obj["bbox"] for obj in annotations], dtype=torch.float32).reshape(-1, 4)
            if len(boxes):
                boxes[:, 2:] += boxes[:, :2]
                boxes[:, 0::2].clamp_(0, width)
                boxes[:, 1::2].clamp_(0, height)
        labels = torch.as_tensor([obj["category_id"] for obj in annotations], dtype=torch.int64)
        if self.remap_mscoco_category:
            labels = torch.as_tensor(
                [self.category2label[obj["category_id"]] for obj in annotations],
                dtype=torch.int64,
            )
        apex = torch.as_tensor([obj.get("apex", [float("nan"), float("nan")]) for obj in annotations], dtype=torch.float32).reshape(-1, 2)
        # A hull-only annotation has a valid apex and no supervised directions.
        # Fill its two tensor slots with finite vectors for geometric transforms.
        ray_flags = [obj.get("ray_valid", obj.get("arm_valid", obj.get("v_valid", True)))
                     for obj in annotations]
        if not all(isinstance(flag, bool) for flag in ray_flags):
            raise ValueError("ray_valid must be boolean")
        ray_valid = torch.tensor(ray_flags, dtype=torch.bool)
        directions = [obj.get("rays", obj.get("arms")) if flag else [[1., 0.], [0., 1.]]
                      for obj, flag in zip(annotations, ray_flags)]
        rays = torch.as_tensor(directions, dtype=torch.float32).reshape(-1, 2, 2)
        v_valid = torch.tensor([obj.get("v_valid", flag) for obj, flag in zip(annotations, ray_flags)], dtype=torch.bool)
        wake_obb_values = []
        wake_obb_corners_values = []
        wake_obb_valid_values = []
        for obj in (annotations if enable_wake_obb else []):
            raw_corners = obj.get("wake_obb_corners")
            raw_obb = obj.get("wake_obb")
            try:
                if raw_corners is not None:
                    corners = torch.as_tensor(raw_corners, dtype=torch.float32).reshape(4, 2)
                    obb = _obb_from_corners(corners.unsqueeze(0))[0]
                elif raw_obb is not None:
                    obb = torch.as_tensor(raw_obb, dtype=torch.float32).reshape(5)
                    if not bool(torch.isfinite(obb).all() and (obb[2:4] > 0).all()):
                        raise ValueError("wake_obb requires finite positive geometry")
                    corners = _obb_corners_from_params(obb.unsqueeze(0))[0]
                    obb = _obb_from_corners(corners.unsqueeze(0))[0]
                else:
                    raise ValueError("missing wake_obb and wake_obb_corners")
                valid = bool(torch.isfinite(obb).all() and (obb[2:4] > 0).all())
            except (TypeError, ValueError, RuntimeError):
                obb = torch.full((5,), float("nan"))
                corners = torch.full((4, 2), float("nan"))
                valid = False
            wake_obb_values.append(obb)
            wake_obb_corners_values.append(corners)
            wake_obb_valid_values.append(valid)
        wake_obb = torch.stack(wake_obb_values) if wake_obb_values else torch.empty((0, 5))
        wake_obb_corners = (
            torch.stack(wake_obb_corners_values) if wake_obb_corners_values else torch.empty((0, 4, 2))
        )
        wake_obb_valid = torch.as_tensor(wake_obb_valid_values, dtype=torch.bool)
        finite = torch.isfinite(apex).all(-1) & torch.isfinite(rays).all(dim=(-1, -2))
        positive_area = torch.ones(len(annotations), dtype=torch.bool)
        if not self.apex_ray:
            finite = finite & torch.isfinite(boxes).all(-1)
            positive_area = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        nonzero_arms = (rays.norm(dim=-1) > 1e-6).all(-1)
        in_bounds = (
            (apex[:, 0] >= 0) & (apex[:, 0] <= width)
            & (apex[:, 1] >= 0) & (apex[:, 1] <= height)
        )
        keep = finite & positive_area & nonzero_arms & in_bounds
        if not self.apex_ray:
            keep = keep & v_valid
        if len(annotations) and not bool(keep.all()):
            bad_ids = [annotations[i].get("id") for i in torch.where(~keep)[0].tolist()]
            raise ValueError(f"invalid V annotations in image {image_id}: {bad_ids}")
        if enable_wake_obb and len(annotations) and not bool(wake_obb_valid[keep].all()):
            bad_ids = [annotations[i].get("id") for i in torch.where(keep & ~wake_obb_valid)[0].tolist()]
            raise ValueError(f"invalid wake OBB annotations in image {image_id}: {bad_ids}")

        if boxes is not None:
            boxes = boxes[keep]
        labels, apex, rays, v_valid = labels[keep], apex[keep], safe_normalize(rays[keep]), v_valid[keep]
        target = {
            "labels": labels,
            "apex": apex,
            "rays": rays,
            "v_valid": v_valid,
            "ray_valid": ray_valid[keep],
            "ignore_polygons_original": torch.as_tensor(
                image_info.get("ignore_polygons", []), dtype=torch.float32
            ).reshape(-1, 4, 2),
            "area": torch.as_tensor([obj.get("area", 0.0) for obj in annotations], dtype=torch.float32)[keep],
            "iscrowd": torch.as_tensor([obj.get("iscrowd", 0) for obj in annotations], dtype=torch.int64)[keep],
            "image_id": torch.as_tensor([image_id], dtype=torch.int64),
            "image_path": image_path,
            "orig_size": torch.as_tensor([width, height], dtype=torch.int64),
            "size": torch.as_tensor([width, height], dtype=torch.int64),
            "idx": torch.as_tensor([idx], dtype=torch.int64),
            "apex_normalized": False,
            "v_affine": torch.eye(3, dtype=torch.float32),
            "apex_ray": self.apex_ray,
        }
        if enable_wake_obb:
            target["wake_obb"] = wake_obb[keep]
            target["wake_obb_corners"] = wake_obb_corners[keep]
            target["wake_obb_valid"] = wake_obb_valid[keep]
            target["wake_obb_normalized"] = False
        if boxes is not None:
            target["boxes"] = boxes
        return image, target


@register()
class VCompose(nn.Module):
    """Compose registered transforms without changing stock Compose."""

    def __init__(self, ops=None, policy=None):
        super().__init__()
        transforms = []
        for spec in ops or []:
            if isinstance(spec, dict):
                spec = dict(spec)
                name = spec.pop("type")
                entry = GLOBAL_CONFIG[name]
                transforms.append(getattr(entry["_pymodule"], entry["_name"])(**spec))
            elif isinstance(spec, nn.Module):
                transforms.append(spec)
            else:
                raise TypeError(f"unsupported transform specification: {spec!r}")
        self.transforms = nn.ModuleList(transforms)
        self.policy = policy or {"name": "default"}
        self.global_samples = 0

    def forward(self, *inputs):
        sample = inputs if len(inputs) > 1 else inputs[0]
        dataset = sample[-1] if isinstance(sample, tuple) and len(sample) == 3 else None
        for transform in self.transforms:
            name = type(transform).__name__
            policy_name = self.policy.get("name", "default")
            if policy_name == "stop_epoch":
                if dataset is not None and dataset.epoch >= self.policy["epoch"] and name in self.policy["ops"]:
                    continue
            elif policy_name == "stop_sample":
                if self.global_samples >= self.policy["sample"] and name in self.policy["ops"]:
                    continue
            sample = transform(sample)
        self.global_samples += 1
        return sample


@register()
class VRandomPhotometricDistort(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.transform = T.RandomPhotometricDistort(p=p)

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        return _pack(self.transform(image), target, dataset)


@register()
class VResize(nn.Module):
    def __init__(self, size, interpolation="bilinear", antialias=True):
        super().__init__()
        self.size = tuple(size) if isinstance(size, Iterable) else (int(size), int(size))
        self.interpolation = getattr(torchvision.transforms.InterpolationMode, interpolation.upper())
        self.antialias = antialias

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        old_width, old_height = _image_size(image)
        image = F.resize(image, list(self.size), interpolation=self.interpolation, antialias=self.antialias)
        new_width, new_height = _image_size(image)
        sx, sy = new_width / old_width, new_height / old_height
        reference = target.get("boxes", target["apex"])
        scale = torch.tensor([sx, sy], dtype=reference.dtype, device=reference.device)
        if "boxes" in target:
            target["boxes"] = target["boxes"] * scale.repeat(2)
        target["apex"] = target["apex"] * scale
        target["rays"] = safe_normalize(target["rays"] * scale)
        _transform_wake_obb_corners(target, lambda corners: corners * scale)
        if "area" in target:
            target["area"] = target["area"] * (sx * sy)
        target["size"] = torch.as_tensor([new_width, new_height], dtype=torch.int64)
        affine = torch.tensor([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=torch.float32)
        _left_multiply_affine(target, affine)
        return _pack(image, target, dataset)


@register()
class VRandomHorizontalFlip(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = float(p)

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        if torch.rand(()) >= self.p:
            return sample
        width, _ = _image_size(image)
        image = F.horizontal_flip(image)
        if "boxes" in target:
            boxes = target["boxes"].clone()
            boxes[:, 0], boxes[:, 2] = width - target["boxes"][:, 2], width - target["boxes"][:, 0]
            target["boxes"] = boxes
        target["apex"][:, 0] = width - target["apex"][:, 0]
        target["rays"][:, :, 0] *= -1
        _transform_wake_obb_corners(
            target, lambda corners: torch.stack((width - corners[..., 0], corners[..., 1]), dim=-1)
        )
        _left_multiply_affine(target, torch.tensor([[-1, 0, width], [0, 1, 0], [0, 0, 1]], dtype=torch.float32))
        return _pack(image, target, dataset)


@register()
class VRandomVerticalFlip(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = float(p)

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        if torch.rand(()) >= self.p:
            return sample
        _, height = _image_size(image)
        image = F.vertical_flip(image)
        if "boxes" in target:
            boxes = target["boxes"].clone()
            boxes[:, 1], boxes[:, 3] = height - target["boxes"][:, 3], height - target["boxes"][:, 1]
            target["boxes"] = boxes
        target["apex"][:, 1] = height - target["apex"][:, 1]
        target["rays"][:, :, 1] *= -1
        _transform_wake_obb_corners(
            target, lambda corners: torch.stack((corners[..., 0], height - corners[..., 1]), dim=-1)
        )
        _left_multiply_affine(target, torch.tensor([[1, 0, 0], [0, -1, height], [0, 0, 1]], dtype=torch.float32))
        return _pack(image, target, dataset)


@register()
class VRotate(nn.Module):
    """Rotate around the image center without expanding the canvas."""

    def __init__(self, angle, fill=0, interpolation="bilinear", remove_outside=True):
        super().__init__()
        self.angle = float(angle)
        self.fill = fill
        self.interpolation = getattr(torchvision.transforms.InterpolationMode, interpolation.upper())
        self.remove_outside = remove_outside

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        width, height = _image_size(image)
        image = F.rotate(image, self.angle, interpolation=self.interpolation, expand=False, fill=self.fill)
        radians = math.radians(self.angle)
        cosine, sine = math.cos(radians), math.sin(radians)
        reference = target.get("boxes", target["apex"])
        linear = torch.tensor([[cosine, sine], [-sine, cosine]], dtype=reference.dtype, device=reference.device)
        center = torch.tensor([width / 2, height / 2], dtype=reference.dtype, device=reference.device)
        target["apex"] = (target["apex"] - center) @ linear.T + center
        target["rays"] = safe_normalize(target["rays"] @ linear.T)
        _transform_wake_obb_corners(
            target, lambda corners: (corners - center) @ linear.T + center
        )
        if "boxes" in target and len(target["boxes"]):
            boxes = target["boxes"]
            corners = torch.stack(
                [boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], dim=1
            )
            corners = (corners - center) @ linear.T + center
            target["boxes"] = torch.cat([corners.amin(1), corners.amax(1)], dim=-1)
            target["boxes"][:, 0::2].clamp_(0, width)
            target["boxes"][:, 1::2].clamp_(0, height)
            target["area"] = (
                (target["boxes"][:, 2] - target["boxes"][:, 0])
                * (target["boxes"][:, 3] - target["boxes"][:, 1])
            )
        affine = torch.eye(3, dtype=torch.float32)
        affine[:2, :2] = linear.cpu().float()
        affine[:2, 2] = center.cpu().float() - affine[:2, :2] @ center.cpu().float()
        _left_multiply_affine(target, affine)
        if self.remove_outside and len(target["apex"]):
            keep = (target["apex"][:, 0] >= 0) & (target["apex"][:, 0] <= width)
            keep = keep & (target["apex"][:, 1] >= 0) & (target["apex"][:, 1] <= height)
            if "boxes" in target:
                keep = keep & (target["boxes"][:, 2] > target["boxes"][:, 0])
                keep = keep & (target["boxes"][:, 3] > target["boxes"][:, 1])
            _filter_instances(target, keep)
        return _pack(image, target, dataset)


@register()
class VCrop(nn.Module):
    def __init__(self, top, left, height, width):
        super().__init__()
        self.top, self.left = int(top), int(left)
        self.height, self.width = int(height), int(width)

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        image = F.crop(image, self.top, self.left, self.height, self.width)
        reference = target.get("boxes", target["apex"])
        shift = torch.tensor([self.left, self.top], dtype=reference.dtype, device=reference.device)
        if "boxes" in target:
            target["boxes"] = target["boxes"] - shift.repeat(2)
            target["boxes"][:, 0::2].clamp_(0, self.width)
            target["boxes"][:, 1::2].clamp_(0, self.height)
        target["apex"] = target["apex"] - shift
        _transform_wake_obb_corners(target, lambda corners: corners - shift)
        keep = (
            (target["apex"][:, 0] >= 0) & (target["apex"][:, 0] <= self.width)
            & (target["apex"][:, 1] >= 0) & (target["apex"][:, 1] <= self.height)
        )
        if "boxes" in target:
            keep = keep & (target["boxes"][:, 2] > target["boxes"][:, 0])
            keep = keep & (target["boxes"][:, 3] > target["boxes"][:, 1])
        _filter_instances(target, keep)
        if "boxes" in target:
            target["area"] = (target["boxes"][:, 2] - target["boxes"][:, 0]) * (target["boxes"][:, 3] - target["boxes"][:, 1])
        target["size"] = torch.as_tensor([self.width, self.height], dtype=torch.int64)
        _left_multiply_affine(target, torch.tensor([[1, 0, -self.left], [0, 1, -self.top], [0, 0, 1]], dtype=torch.float32))
        return _pack(image, target, dataset)


@register()
class VPad(nn.Module):
    def __init__(self, padding, fill=0, padding_mode="constant"):
        super().__init__()
        if isinstance(padding, int):
            padding = [padding] * 4
        elif len(padding) == 2:
            padding = [padding[0], padding[1], padding[0], padding[1]]
        self.padding = tuple(int(value) for value in padding)
        self.fill, self.padding_mode = fill, padding_mode

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        left, top, right, bottom = self.padding
        image = F.pad(image, list(self.padding), fill=self.fill, padding_mode=self.padding_mode)
        reference = target.get("boxes", target["apex"])
        shift = torch.tensor([left, top], dtype=reference.dtype, device=reference.device)
        if "boxes" in target:
            target["boxes"] = target["boxes"] + shift.repeat(2)
        target["apex"] = target["apex"] + shift
        _transform_wake_obb_corners(target, lambda corners: corners + shift)
        width, height = _image_size(image)
        target["size"] = torch.as_tensor([width, height], dtype=torch.int64)
        _left_multiply_affine(target, torch.tensor([[1, 0, left], [0, 1, top], [0, 0, 1]], dtype=torch.float32))
        return _pack(image, target, dataset)


@register()
class VConvertPILImage(nn.Module):
    def __init__(self, dtype="float32", scale=True):
        super().__init__()
        self.dtype, self.scale = dtype, scale

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        if isinstance(image, Image.Image):
            image = F.pil_to_tensor(image)
        image = image.to(getattr(torch, self.dtype))
        if self.scale:
            image = image / 255.0
        return _pack(image, target, dataset)


@register()
class VConvertBoxes(nn.Module):
    """Convert xyxy boxes and normalize both boxes and apex."""

    def __init__(self, fmt="cxcywh", normalize=True):
        super().__init__()
        self.fmt, self.normalize = fmt.lower(), normalize

    def forward(self, sample):
        image, target, dataset = _unpack(sample)
        if "boxes" in target and self.fmt != "xyxy":
            target["boxes"] = torchvision.ops.box_convert(target["boxes"], "xyxy", self.fmt)
        _sync_wake_obb(target)
        if self.normalize:
            width, height = _image_size(image)
            reference = target.get("boxes", target["apex"])
            scale = torch.tensor([width, height], dtype=reference.dtype, device=reference.device)
            if "boxes" in target:
                target["boxes"] = target["boxes"] / scale.repeat(2)
            target["apex"] = target["apex"] / scale
            target["apex_normalized"] = True
            if "wake_obb" in target:
                # Isotropic normalization preserves the OBB angle on rectangular canvases.
                obb_scale = float(max(width, height))
                with _autocast_disabled(target["wake_obb"]):
                    target["wake_obb"][:, :4] = target["wake_obb"][:, :4].float() / obb_scale
                    if "wake_obb_corners" in target:
                        target["wake_obb_corners"] = target["wake_obb_corners"].float() / obb_scale
                target["wake_obb_normalized"] = True
                target["wake_obb_scale"] = obb_scale
        return _pack(image, target, dataset)


def restore_v_geometry(
    apex: torch.Tensor,
    rays: torch.Tensor,
    target: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore transformed Apex–Ray geometry to original pixel coordinates."""
    if target.get("apex_normalized", False):
        apex = apex * target["size"].to(device=apex.device, dtype=apex.dtype)
    affine = target["v_affine"].to(device=apex.device, dtype=apex.dtype)
    inverse = torch.linalg.inv(affine)
    homogeneous = torch.cat([apex, torch.ones_like(apex[..., :1])], dim=-1)
    restored_apex = (homogeneous @ inverse.T)[..., :2]
    restored_arms = safe_normalize(rays @ inverse[:2, :2].T)
    return restored_apex, restored_arms
