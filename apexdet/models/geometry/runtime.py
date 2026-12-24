"""Runtime helpers shared by the independent V-head entry points."""

from __future__ import annotations

import json
import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageOps

from .evaluator import make_direct_vscore_evaluator


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_targets(targets, device):
    return [
        {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in target.items()}
        for target in targets
    ]


def grouped_loss_values(loss_dict) -> dict[str, float]:
    values = {key: float(value.detach()) for key, value in loss_dict.items()}
    grouped = {
        "total": sum(values.values()),
        "classification": sum(
            value for key, value in values.items()
            if key.startswith(("loss_vfl", "loss_focal"))
        ),
        "apex": sum(value for key, value in values.items() if key.startswith("loss_apex")),
        "arm": sum(value for key, value in values.items() if key.startswith("loss_arm")),
    }
    if any(key.startswith(("loss_bbox", "loss_giou", "loss_fgl", "loss_ddf")) for key in values):
        grouped["hbb_auxiliary"] = sum(
            value for key, value in values.items()
            if key.startswith(("loss_bbox", "loss_giou", "loss_fgl", "loss_ddf"))
        )
    return grouped


def validation_loss_forward(model, samples, device, amp):
    """Produce training-shaped auxiliary outputs without mutating model buffers.

    Stock DFINECriterion requires ``aux_outputs``. Metrics still use a normal
    eval forward; this second loss-only forward enables auxiliary outputs while
    disabling normalization updates, dropout and denoising targets.
    """
    training_flags = {module: module.training for module in model.modules()}
    decoder = model.base_model.decoder
    # Native decoding has no denoising branch.  Keep this helper compatible
    # with that decoder while preserving the old save/restore behavior for
    # stock and Apex–Ray decoders that expose ``num_denoising``.
    has_num_denoising = hasattr(decoder, "num_denoising")
    num_denoising = getattr(decoder, "num_denoising", 0)
    had_numeric_eval = hasattr(model, "_native_validation_numeric_eval")
    numeric_eval = getattr(model, "_native_validation_numeric_eval", False)
    if getattr(model, "apex_ray", False):
        model._native_validation_numeric_eval = True
    model.train()
    if has_num_denoising:
        decoder.num_denoising = 0
    for module in model.modules():
        if isinstance(
            module,
            (nn.modules.batchnorm._BatchNorm, nn.modules.dropout._DropoutNd),
        ):
            module.eval()
    try:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp and device.type == "cuda",
        ):
            return model(samples, targets=None)
    finally:
        if getattr(model, "apex_ray", False):
            if had_numeric_eval:
                model._native_validation_numeric_eval = numeric_eval
            else:
                delattr(model, "_native_validation_numeric_eval")
        if has_num_denoising:
            decoder.num_denoising = num_denoising
        for module, training in training_flags.items():
            module.training = training


def checkpoint_model_state(checkpoint: dict, prefer_ema: bool = True) -> dict:
    if prefer_ema and "ema" in checkpoint and isinstance(checkpoint["ema"], dict):
        return checkpoint["ema"].get("module", checkpoint["ema"])
    return checkpoint.get("model", checkpoint)


def _native_contract_for_weight_load(model, criterion, expected, *, branch, context):
    from ..apex_ray.model import (
        native_geometry_contract,
        native_geometry_contract_differences,
    )

    if criterion is None:
        raise RuntimeError(f"{context} requires criterion to verify the native r_fixed contract")
    if isinstance(expected, dict) and "runtime_geometry_contract" in expected:
        expected = expected["runtime_geometry_contract"]
    if isinstance(expected, dict) and "model" in expected and expected.get("schema") != "apexdet_checkpoint_contract.v1":
        raise RuntimeError(f"{context} unsupported checkpoint geometry contract schema: {expected.get('schema')}")
    expected_branch = expected.get(branch) if isinstance(expected, dict) else None
    if expected_branch is None and isinstance(expected, dict) and "mode" in expected:
        expected_branch = expected
    if expected_branch is None:
        raise RuntimeError(f"{context} has no {branch} geometry evidence")
    actual = native_geometry_contract(model, criterion)
    differences = native_geometry_contract_differences(expected_branch, actual)
    if differences:
        raise RuntimeError(f"{context} native geometry contract mismatch: {differences}")
    return actual


def _external_native_contract(path_or_value, checkpoint_path: Path):
    if isinstance(path_or_value, (str, Path)):
        evidence_path = Path(path_or_value)
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence_ref = str(evidence_path.resolve())
    else:
        evidence = path_or_value
        evidence_ref = "in_memory_external_evidence"
    associated = evidence.get("checkpoint", {})
    evidence_source = evidence.get("evidence_source", {})
    recorded_sha = (
        evidence.get("checkpoint_sha256")
        or associated.get("sha256")
        or (evidence_source.get("checkpoint_sha256") if isinstance(evidence_source, dict) else None)
    )
    if recorded_sha is None:
        raise RuntimeError("external native contract must identify the exact checkpoint SHA256")
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if recorded_sha != digest:
        raise RuntimeError(
            f"external native contract checkpoint SHA mismatch: expected {recorded_sha}, got {digest}"
        )
    contract = evidence.get("runtime_geometry_contract", evidence.get("contract"))
    if contract is None and "model" in evidence:
        contract = evidence
    if contract is None:
        raise RuntimeError("external native contract evidence has no runtime_geometry_contract")
    evidence_sha = hashlib.sha256(Path(evidence_ref).read_bytes()).hexdigest() if evidence_ref != "in_memory_external_evidence" else None
    return contract, {
        "kind": "external",
        "path": evidence_ref,
        "evidence_sha256": evidence_sha,
        "checkpoint_sha256": recorded_sha,
    }


def load_model_weights(
    model,
    checkpoint_path: str | Path,
    prefer_ema: bool = True,
    *,
    criterion=None,
    external_contract=None,
) -> dict:
    """Load either a stock D-FINE checkpoint or a V-head checkpoint.

    Stock keys are mapped under ``base_model.``. Only exact-shape tensors are
    loaded, making COCO class-head mismatches explicit and reproducible.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint_model_state(checkpoint, prefer_ema=prefer_ema)
    is_native_model = bool(getattr(model, "apex_ray", False))
    native_state = is_native_model and (
        checkpoint.get("checkpoint_kind") == "apexdet_epoch"
        or "runtime_geometry_contract" in checkpoint
        or any(key.startswith(("apex_proposal_head.", "apex_ray_position_embedding.")) for key in source)
    )
    native_contract_evidence = None
    if bool(getattr(model, "apex_ray", False)) and native_state:
        expected_contract = checkpoint.get("runtime_geometry_contract")
        if expected_contract is None:
            if external_contract is None:
                raise RuntimeError(
                    "native weights have no runtime_geometry_contract; provide exact external checkpoint evidence"
                )
            expected_contract, native_contract_evidence = _external_native_contract(
                external_contract, checkpoint_path
            )
        branch = "ema" if prefer_ema and checkpoint.get("ema") else "model"
        _native_contract_for_weight_load(
            model,
            criterion,
            expected_contract,
            branch=branch,
            context="native checkpoint before weight load",
        )
    if is_native_model:
        # Native migration has an exact allowlist and strict shape checks.
        # The generic legacy loader below intentionally remains unchanged.
        transfer_source = "directed" if native_state else (
            "apex_dr" if any(key.startswith("apex_dist_heads.") for key in source) else "stock"
        )
        incompatible = model.load_compatible_state_dict(source, source=transfer_source)
        if native_state:
            _native_contract_for_weight_load(
                model, criterion, expected_contract, branch=branch,
                context="native checkpoint after weight load",
            )
        report = (
            {"source": "directed", "mapped_keys": len(source), "dropped_keys": [], "unexpected_keys": [], "shape_mismatch_skips": []}
            if native_state else dict(model.last_checkpoint_load_report)
        )
        report.update({
            "checkpoint": str(checkpoint_path.resolve()),
            "source_state": "ema" if prefer_ema and checkpoint.get("ema") else "model",
            "matched_tensors": len(source) - len(report.get("dropped_keys", [])),
            "missing_keys": list(incompatible.missing_keys),
        })
        if native_state:
            report["runtime_geometry_contract_evidence"] = native_contract_evidence or {"kind": "checkpoint_metadata"}
        return report
    destination = model.state_dict()
    matched, used_source, shape_mismatch = {}, set(), []
    for destination_key, destination_value in destination.items():
        candidates = [destination_key]
        if destination_key.startswith("base_model."):
            candidates.append(destination_key[len("base_model.") :])
        for source_key in candidates:
            if source_key not in source:
                continue
            if source[source_key].shape == destination_value.shape:
                matched[destination_key] = source[source_key]
                used_source.add(source_key)
                break
            shape_mismatch.append(
                {
                    "destination": destination_key,
                    "source": source_key,
                    "destination_shape": list(destination_value.shape),
                    "source_shape": list(source[source_key].shape),
                }
            )
            break
    incompatible = model.load_state_dict(matched, strict=False)
    if bool(getattr(model, "apex_ray", False)) and native_state:
        _native_contract_for_weight_load(
            model,
            criterion,
            expected_contract,
            branch=branch,
            context="native checkpoint after weight load",
        )
    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "source_state": "ema" if prefer_ema and "ema" in checkpoint else "model",
        "matched_tensors": len(matched),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": sorted(set(source) - used_source),
        "shape_mismatch": shape_mismatch,
    }
    if native_state:
        report["runtime_geometry_contract_evidence"] = (
            native_contract_evidence or {"kind": "checkpoint_metadata"}
        )
    return report


def prediction_from_ground_truth(target: dict) -> dict:
    scale = target["orig_size"].to(dtype=target["apex"].dtype, device=target["apex"].device)
    apex = target["apex"] * scale if target.get("apex_normalized", False) else target["apex"]
    return {
        "scores": torch.ones(len(target["labels"]), device=apex.device),
        "labels": target["labels"].clone(),
        "apex": apex,
        "rays": target["rays"].clone(),
    }


@torch.no_grad()
def evaluate_vhead(
    model,
    postprocessor,
    data_loader,
    device,
    evaluator_config: dict | None = None,
    gt_as_prediction: bool = False,
    max_batches: int | None = None,
    amp: bool = False,
    criterion=None,
    loss_context: dict | None = None,
) -> dict:
    evaluator_config = dict(evaluator_config or {})
    evaluator_version = evaluator_config.pop("direct_vscore_version", "v2")
    evaluator = make_direct_vscore_evaluator(evaluator_version, **evaluator_config)
    grouped_loss_sums = defaultdict(float)
    component_loss_sums = defaultdict(float)
    loss_batches = 0
    if model is not None:
        model.eval()
    if criterion is not None:
        criterion.eval()
    for batch_index, (samples, targets) in enumerate(data_loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        targets_device = move_targets(targets, device)
        if gt_as_prediction:
            predictions = [prediction_from_ground_truth(target) for target in targets_device]
        else:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp and device.type == "cuda",
            ):
                samples_device = samples.to(device)
                outputs = model(samples_device)
            if criterion is not None:
                context = {
                    "epoch": 0,
                    "step": 0,
                    "global_step": 0,
                    "epoch_step": max(len(data_loader), 1),
                    **(loss_context or {}),
                }
                loss_outputs = validation_loss_forward(
                    model, samples_device, device, amp,
                )
                with torch.autocast(device_type=device.type, enabled=False):
                    loss_dict = criterion(loss_outputs, targets_device, **context)
                grouped = grouped_loss_values(loss_dict)
                for key, value in grouped.items():
                    grouped_loss_sums[key] += value
                for key, value in loss_dict.items():
                    component_loss_sums[key] += float(value.detach())
                loss_batches += 1
            original_sizes = torch.stack([target["orig_size"] for target in targets_device])
            predictions = postprocessor(outputs, original_sizes)
        evaluator.update(predictions, targets_device)
    result = evaluator.summarize()
    if criterion is not None:
        denominator = max(loss_batches, 1)
        result["validation_loss"] = {
            "batches": loss_batches,
            **{key: value / denominator for key, value in grouped_loss_sums.items()},
            "components": {
                key: value / denominator for key, value in component_loss_sums.items()
            },
        }
    return result


def draw_v_predictions(
    model,
    postprocessor,
    data_loader,
    device,
    output_path: Path,
    score_threshold: float = 0.25,
    max_images: int = 16,
) -> None:
    model.eval()
    tiles = []
    with torch.no_grad():
        for samples, targets in data_loader:
            outputs = model(samples.to(device))
            original_sizes = torch.stack([target["orig_size"] for target in targets]).to(device)
            predictions = postprocessor(outputs, original_sizes)
            for target, prediction in zip(targets, predictions):
                image = Image.open(target["image_path"]).convert("RGB")
                draw = ImageDraw.Draw(image)
                width, height = image.size
                ray_length = 0.12 * min(width, height)  # display-only diagnostic length
                gt_apex = target["apex"]
                if target.get("apex_normalized", False):
                    gt_apex = gt_apex * torch.tensor([width, height], dtype=gt_apex.dtype)
                for apex, rays in zip(gt_apex.tolist(), target["rays"].tolist()):
                    draw.ellipse([apex[0] - 4, apex[1] - 4, apex[0] + 4, apex[1] + 4], fill=(255, 60, 60))
                    for arm in rays:
                        draw.line([apex, [apex[0] + ray_length * arm[0], apex[1] + ray_length * arm[1]]], fill=(255, 60, 60), width=4)
                keep = torch.where(prediction["scores"] >= score_threshold)[0]
                if len(keep) > 10:
                    keep = keep[torch.topk(prediction["scores"][keep], 10).indices]
                for index in keep.tolist():
                    apex = prediction["apex"][index].detach().cpu().tolist()
                    rays = prediction["rays"][index].detach().cpu().tolist()
                    draw.ellipse([apex[0] - 3, apex[1] - 3, apex[0] + 3, apex[1] + 3], fill=(50, 255, 100))
                    for arm in rays:
                        draw.line([apex, [apex[0] + ray_length * arm[0], apex[1] + ray_length * arm[1]]], fill=(50, 255, 100), width=3)
                tile = ImageOps.fit(image, (320, 320))
                label = Image.new("RGB", (320, 26), (20, 20, 20))
                ImageDraw.Draw(label).text(
                    (5, 5),
                    f"id={int(target['image_id'])} gt={len(gt_apex)} pred={len(keep)}",
                    fill="white",
                )
                combined = Image.new("RGB", (320, 346), (20, 20, 20))
                combined.paste(tile, (0, 0)); combined.paste(label, (0, 320))
                tiles.append(combined)
                if len(tiles) >= max_images:
                    break
            if len(tiles) >= max_images:
                break
    if not tiles:
        return
    columns, rows = 4, math.ceil(len(tiles) / 4)
    sheet = Image.new("RGB", (columns * 320, rows * 346), (20, 20, 20))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 320, (index // columns) * 346))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
