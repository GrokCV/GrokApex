"""Per-instance ray availability and training-only ignore regions."""
import torch


def ray_mask(target):
    for field in ("ray_valid", "arm_valid", "v_valid"):
        if field in target:
            return target[field].bool()
    return torch.ones(len(target["apex"]), device=target["apex"].device, dtype=torch.bool)


def has_regions(targets):
    return any(t.get("ignore_polygons_original") is not None
               and t["ignore_polygons_original"].numel() for t in targets)


def inside_ignored(points, target):
    """Test normalized positions against transformed convex quadrilaterals."""
    polygons = target.get("ignore_polygons_original")
    result = torch.zeros(points.shape[:-1], dtype=torch.bool, device=points.device)
    if polygons is None or not polygons.numel():
        return result
    with torch.autocast(device_type=points.device.type, enabled=False):
        polygons = polygons.to(device=points.device, dtype=torch.float32)
        corners = torch.cat((polygons, torch.ones_like(polygons[..., :1])), dim=-1)
        mapped = (corners @ target["v_affine"].to(polygons).T)[..., :2]
        normalized = mapped / target["size"].to(polygons)
        # Limit memory use on high-resolution feature maps and crowded images.
        positions = points.detach().reshape(-1, 2).float()
        for start in range(0, len(positions), 4096):
            block = positions[start:start + 4096]
            hits = result.view(-1)[start:start + len(block)]
            for poly in normalized.split(16):
                edge = (poly.roll(-1, dims=1) - poly)[:, None]
                delta = block[None, :, None, :] - poly[:, None]
                cross = edge[..., 0] * delta[..., 1] - edge[..., 1] * delta[..., 0]
                hits |= ((cross >= -1e-7).all(-1) | (cross <= 1e-7).all(-1)).any(0)
    return result
