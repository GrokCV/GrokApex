"""Deterministic CenterNet target generation for normalized V annotations."""

from __future__ import annotations

import math
from collections import defaultdict
from ..geometry.supervision import ray_mask

import torch


def compute_gaussian_radius(det_size, min_overlap: float = 0.7) -> int:
    """CornerNet/CenterNet radius for (height, width) in feature-map pixels."""
    height, width = [float(v) for v in det_size]
    min_overlap = float(min_overlap)
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1))
    r1 = (b1 - sq1) / 2.0
    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    sq2 = math.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2))
    r2 = (b2 - sq2) / (2.0 * a2)
    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    sq3 = math.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3))
    r3 = (b3 + sq3) / (2.0 * a3)
    return max(0, int(math.floor(min(r1, r2, r3))))


def normalized_apex_to_grid(apex, output_size):
    """Map normalized ``(x,y)`` apex coordinates to integer cell + fraction."""
    h, w = int(output_size[0]), int(output_size[1])
    apex = torch.as_tensor(apex)
    gx = apex[..., 0] * w
    gy = apex[..., 1] * h
    ix = gx.floor().long().clamp(0, max(w - 1, 0))
    iy = gy.floor().long().clamp(0, max(h - 1, 0))
    # For a boundary coordinate (normalized value exactly 1), clamping the
    # cell index leaves a legal last cell while retaining offset=1.0.  This is
    # the literal gx-ix convention and makes decode round-trips exact.
    frac_x = gx - ix.to(gx.dtype)
    frac_y = gy - iy.to(gy.dtype)
    return torch.stack((ix, iy), dim=-1), torch.stack((frac_x, frac_y), dim=-1)


def decode_grid_coordinates(cell, offset, output_size):
    """Inverse of :func:`normalized_apex_to_grid`, returning normalized x/y."""
    h, w = int(output_size[0]), int(output_size[1])
    cell = torch.as_tensor(cell)
    offset = torch.as_tensor(offset)
    return torch.stack(
        ((cell[..., 0].to(offset.dtype) + offset[..., 0]) / max(w, 1),
         (cell[..., 1].to(offset.dtype) + offset[..., 1]) / max(h, 1)), dim=-1
    ).clamp(0.0, 1.0)


def _draw_gaussian(heatmap, center, radius, k=1.0):
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[-2:]
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    if radius <= 0:
        if 0 <= x < width and 0 <= y < height:
            heatmap[y, x] = torch.maximum(heatmap[y, x], heatmap.new_tensor(k))
        return
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy = torch.arange(y0, y1, device=heatmap.device, dtype=heatmap.dtype)[:, None]
    xx = torch.arange(x0, x1, device=heatmap.device, dtype=heatmap.dtype)[None, :]
    gaussian = torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma * sigma)) * float(k)
    heatmap[y0:y1, x0:x1] = torch.maximum(heatmap[y0:y1, x0:x1], gaussian)


def generate_dense_targets(
    targets,
    output_size,
    image_size=(640, 640),
    min_overlap=0.7,
    radius_mode="box",
    r_fixed=None,
):
    """Create heatmap/offset/arm targets and deterministic collision audit.

    ``targets`` use the post-transform normalized fields from
    ``WakeShipDetection``.  A single offset/arm slot exists per cell; on a
    collision the apex nearest the cell centre is retained.
    """
    if radius_mode not in {"box", "fixed"}:
        raise ValueError("radius_mode must be 'box' or 'fixed'")
    if radius_mode == "fixed":
        if r_fixed is None or int(r_fixed) < 0:
            raise ValueError("fixed radius_mode requires a non-negative r_fixed")
        r_fixed = int(r_fixed)
    h, w = int(output_size[0]), int(output_size[1])
    device = targets[0]["apex"].device if targets else torch.device("cpu")
    dtype = targets[0]["apex"].dtype if targets else torch.float32
    batch = len(targets)
    heatmap = torch.zeros((batch, 1, h, w), device=device, dtype=dtype)
    offset = torch.zeros((batch, 2, h, w), device=device, dtype=dtype)
    rays = torch.zeros((batch, 4, h, w), device=device, dtype=dtype)
    offset_mask = torch.zeros((batch, 1, h, w), device=device, dtype=dtype)
    arm_mask = torch.zeros((batch, 1, h, w), device=device, dtype=dtype)
    audit = []
    iw, ih = float(image_size[1]), float(image_size[0])
    for bi, target in enumerate(targets):
        apex = target.get("apex", torch.empty((0, 2), device=device, dtype=dtype))
        boxes = target.get("boxes")
        if radius_mode == "box" and boxes is None and len(apex):
            raise KeyError("radius_mode='box' requires target['boxes']")
        if boxes is None:
            boxes = torch.empty((0, 4), device=device, dtype=dtype)
        target_arms = target.get("rays", torch.empty((0, 2, 2), device=device, dtype=dtype))
        valid = ray_mask(target)
        cells = defaultdict(list)
        for gi in range(len(apex)):
            cell, frac = normalized_apex_to_grid(apex[gi], (h, w))
            ix, iy = int(cell[0]), int(cell[1])
            cells[(iy, ix)].append((gi, frac))
            if radius_mode == "fixed":
                radius = r_fixed
            else:
                if gi >= len(boxes):
                    raise ValueError("target['boxes'] must align with target['apex']")
                bw = float(boxes[gi, 2] * iw / 4.0)
                bh = float(boxes[gi, 3] * ih / 4.0)
                radius = compute_gaussian_radius((bh, bw), min_overlap)
            _draw_gaussian(heatmap[bi, 0], (ix, iy), radius)
        collisions = 0
        collision_instances = 0
        examples = []
        for (iy, ix), members in cells.items():
            if len(members) > 1:
                collisions += 1
                collision_instances += len(members)
                if len(examples) < 10:
                    examples.append(int(target.get("image_id", torch.tensor([-1]))[0]))
            # nearest apex to cell centre; stable tie-break by annotation order
            chosen = min(members, key=lambda item: (float(((item[1] - 0.5) ** 2).sum()), item[0]))
            gi, frac = chosen
            offset[bi, :, iy, ix] = frac
            rays[bi, :, iy, ix] = target_arms[gi].reshape(-1)
            offset_mask[bi, 0, iy, ix] = 1
            arm_mask[bi, 0, iy, ix] = valid[gi]
        audit.append({"image_id": examples[0] if examples else int(target.get("image_id", torch.tensor([-1]))[0]),
                      "gt_count": len(apex), "cell_collisions": collisions,
                      "collision_instances": collision_instances, "example_image_ids": examples})
    total_gt = sum(row["gt_count"] for row in audit)
    total_collisions = sum(row["cell_collisions"] for row in audit)
    total_instances = sum(row["collision_instances"] for row in audit)
    summary = {"gt_total": total_gt, "same_cell_collisions": total_collisions,
               "collision_instances": total_instances,
               "collision_rate": total_collisions / total_gt if total_gt else 0.0,
               "images_with_collisions": sum(row["cell_collisions"] > 0 for row in audit),
               "typical_image_ids": [row["image_id"] for row in audit if row["cell_collisions"]][:20]}
    return {"heatmap": heatmap, "offset": offset, "rays": rays,
            "offset_mask": offset_mask, "arm_mask": arm_mask,
            "audit": summary, "per_image_audit": audit}
