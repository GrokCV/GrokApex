"""Train and validate ApexDet with wake-only or mixed supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import apexdet  # noqa: F401
from apexdet.core import YAMLConfig
from apexdet.optim.ema import ModelEMA
from apexdet.solver.det_engine import _scaler_found_inf
from apexdet.models.geometry.runtime import (
    grouped_loss_values,
    evaluate_vhead,
    move_targets,
    validation_loss_forward,
)
from apexdet.models.geometry.evaluator import make_direct_vscore_evaluator
from apexdet.models.geometry.apex_evaluator import evaluate_apex_records
from apexdet.models.geometry.geometry import directed_angle_error
from apexdet.models.apex_ray.model import (
    NATIVE_GEOMETRY_CONTRACT_SCHEMA,
    assert_native_geometry_contract,
    native_geometry_contract,
    native_geometry_contract_differences,
)
from tools.training_utils import (
    finite_grad_stats,
    finite_tree,
    freeze_backbone_encoder,
    keep_frozen_modules_eval,
    optimizer_state_finite,
    parameter_delta,
    parameter_snapshot,
    seed_everything,
)
from tools.training_utils import autocast_for, sha256


CONFIG = ROOT / "configs/apexdet_wakeship.yml"
CHECKPOINT = ROOT / "weights/dfine_s_coco.pth"
EXPECTED_SOURCE_SHA = "48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89"
RUN_STATE_SCHEMA = "v_apexdet_run_state.v1"
CHECKPOINT_CONTRACT_SCHEMA = "apexdet_checkpoint_contract.v1"

# The ablation names are deliberately kept in the runner as a small protocol
# registry.  This makes a typo in a YAML marker fail before an expensive model
# is built or a training job is started.  The model owns the actual behavior;
# the runner only verifies that the requested experiment is the one that was
# constructed.
NATIVE_ABLATION_VARIANTS = {
    "E1": "fixed_reference",
    "E2": "apex_only",
    "E3": "apex_point",
    "E4": "static_feedback",
    "C2": "canonical_initial_arms",
    "C3": "proposal_free",
    "V1": "fixed_direction_point",
}
NATIVE_ABLATION_PROTOCOL = "native_ablation_s3"


def _jsonable(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _finite_summary(value, *, batch_index=None, image_ids=None):
    """Summarize finiteness without changing or filtering the value."""
    summary = {
        "finite": True,
        "tensor_count": 0,
        "nonfinite_tensor_count": 0,
        "nonfinite_elements": 0,
        "nan_elements": 0,
        "inf_elements": 0,
        "first_nonfinite_path": None,
        "first_nonfinite_batch": batch_index,
        "first_nonfinite_image_ids": [],
        "nonfinite_samples": [],
    }

    def visit(item, path, prediction_row=None):
        if torch.is_tensor(item):
            summary["tensor_count"] += 1
            detached = item.detach()
            mask = torch.isfinite(detached)
            bad = int((~mask).sum().item())
            if bad:
                summary["finite"] = False
                summary["nonfinite_tensor_count"] += 1
                summary["nonfinite_elements"] += bad
                summary["nan_elements"] += int(torch.isnan(detached).sum().item())
                summary["inf_elements"] += int(torch.isinf(detached).sum().item())
                affected = []
                if image_ids is not None:
                    if prediction_row is not None:
                        affected = [int(image_ids[prediction_row])]
                    elif item.ndim and item.shape[0] == len(image_ids):
                        row_mask = (~mask).reshape(item.shape[0], -1).any(dim=1)
                        affected = [int(image_ids[i]) for i in row_mask.nonzero().flatten().cpu().tolist()]
                room = 64 - len(summary["nonfinite_samples"])
                if room > 0:
                    for location in (~mask).nonzero(as_tuple=False)[:room].cpu().tolist():
                        record = {"path": path, "index": location, "batch_index": batch_index}
                        if prediction_row is not None:
                            record["image_id"] = int(image_ids[prediction_row])
                            if location:
                                record["query_index"] = location[0]
                        elif image_ids is not None and location and item.shape[0] == len(image_ids):
                            record["image_id"] = int(image_ids[location[0]])
                            if len(location) >= 2 and "pred_" in path:
                                record["query_index"] = location[1]
                        summary["nonfinite_samples"].append(record)
                if summary["first_nonfinite_path"] is None:
                    summary["first_nonfinite_path"] = path
                    summary["first_nonfinite_image_ids"] = affected
            return
        if isinstance(item, dict):
            for key, child in item.items():
                visit(child, f"{path}.{key}", prediction_row)
            return
        if isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                is_prediction_list = path == "value" and image_ids is not None and len(item) == len(image_ids) and isinstance(child, dict) and "scores" in child
                visit(child, f"{path}[{index}]", index if is_prediction_list else prediction_row)
            return
        if isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, bool):
            if not math.isfinite(float(item)):
                summary["finite"] = False
                summary["nonfinite_elements"] += 1
                summary["nan_elements"] += int(math.isnan(float(item)))
                summary["inf_elements"] += int(math.isinf(float(item)))
                if summary["first_nonfinite_path"] is None:
                    summary["first_nonfinite_path"] = path

    visit(value, "value")
    return summary


def _merge_finite_summary(target, current, *, batch_index=None, image_ids=None):
    target["finite"] = bool(target["finite"] and current["finite"])
    for key in ("tensor_count", "nonfinite_tensor_count", "nonfinite_elements", "nan_elements", "inf_elements"):
        target[key] += int(current[key])
    target["nonfinite_samples"].extend(current["nonfinite_samples"][:64 - len(target["nonfinite_samples"])])
    if target["first_nonfinite_path"] is None:
        target["first_nonfinite_path"] = current["first_nonfinite_path"]
        if current["first_nonfinite_path"] is not None:
            target["first_nonfinite_batch"] = batch_index
            target["first_nonfinite_image_ids"] = list(current["first_nonfinite_image_ids"] or image_ids or [])


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, value):
    _atomic_write_text(path, json.dumps(_jsonable(value), indent=2, ensure_ascii=False) + "\n")


def _runtime_geometry_contract(model, criterion, ema=None):
    model_contract = native_geometry_contract(model, criterion)
    if model_contract.get("schema") != NATIVE_GEOMETRY_CONTRACT_SCHEMA:
        raise RuntimeError(
            f"unexpected native geometry schema: {model_contract.get('schema')!r}"
        )
    contract = {
        "schema": CHECKPOINT_CONTRACT_SCHEMA,
        "model": model_contract,
        "evidence_source": "constructed_runtime_objects",
    }
    if ema is not None:
        contract["ema"] = native_geometry_contract(ema.module, criterion)
    return contract


def _contract_differences(expected, actual):
    differences = []
    for branch in ("model", "ema"):
        if branch in expected:
            if branch not in actual:
                differences.append({"field": branch, "expected": expected[branch], "actual": "<missing>"})
            else:
                differences.extend(
                    native_geometry_contract_differences(
                        expected[branch], actual[branch], path=f"contract.{branch}"
                    )
                )
    if "model" not in expected:
        differences.append({"field": "contract.model", "expected": "<required>", "actual": "<missing>"})
    return differences


def _validate_checkpoint_contract(expected, model, criterion, ema, *, context):
    if expected.get("schema") != CHECKPOINT_CONTRACT_SCHEMA:
        raise RuntimeError(
            f"{context} contract schema mismatch: expected {CHECKPOINT_CONTRACT_SCHEMA!r}, "
            f"got {expected.get('schema')!r}"
        )
    actual = _runtime_geometry_contract(model, criterion, ema)
    if ema is not None and "ema" not in expected:
        raise RuntimeError(f"{context} has no EMA geometry evidence")
    differences = _contract_differences(expected, actual)
    if differences:
        raise RuntimeError(f"{context} geometry contract mismatch: {differences}")
    return actual


def _load_external_contract(path: Path, checkpoint_path: Path | None = None):
    evidence = json.loads(path.read_text(encoding="utf-8"))
    contract = evidence.get("runtime_geometry_contract", evidence.get("contract", evidence))
    if "model" not in contract:
        contract = {
            "schema": CHECKPOINT_CONTRACT_SCHEMA,
            "model": contract,
            "evidence_source": f"external:{path}",
        }
    source = evidence.get("evidence_source", {})
    if checkpoint_path is not None:
        recorded_sha = evidence.get("checkpoint_sha256")
        if recorded_sha is None and isinstance(source, dict):
            recorded_sha = source.get("checkpoint_sha256")
        if recorded_sha is None:
            raise RuntimeError(
                "external native contract must identify the exact resume checkpoint SHA256"
            )
        actual_sha = sha256(checkpoint_path)
        if recorded_sha != actual_sha:
            raise RuntimeError(
                f"external native contract checkpoint SHA mismatch: expected {recorded_sha}, got {actual_sha}"
            )
    return contract, {
        "kind": "external_contract",
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "checkpoint_sha256": recorded_sha if checkpoint_path is not None else None,
        "evidence_source": evidence.get("evidence_source", "external_file"),
    }


def _capture_rng(sampler_generator, worker_generator):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "sampler_generator": sampler_generator.get_state(),
        "worker_generator": worker_generator.get_state(),
    }


def _restore_rng(state, sampler_generator, worker_generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda_all") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])
    sampler_generator.set_state(state["sampler_generator"])
    worker_generator.set_state(state["worker_generator"])


def _finite_parameters(module):
    return all(bool(torch.isfinite(parameter.detach()).all()) for parameter in module.parameters())


def _optimizer_map(model, optimizer):
    parameter_names = {id(parameter): name for name, parameter in model.named_parameters()}
    seen = []
    groups = []
    for index, group in enumerate(optimizer.param_groups):
        names = [parameter_names[id(parameter)] for parameter in group["params"]]
        seen.extend(names)
        groups.append(
            {
                "index": index,
                "lr": float(group["lr"]),
                "weight_decay": float(group.get("weight_decay", 0.0)),
                "parameter_names": sorted(names),
                "num_parameters": int(sum(model.get_parameter(name).numel() for name in names)),
            }
        )
    trainable = sorted(name for name, parameter in model.named_parameters() if parameter.requires_grad)
    if sorted(seen) != trainable or len(seen) != len(set(seen)):
        missing = sorted(set(trainable) - set(seen))
        duplicate = sorted(name for name in set(seen) if seen.count(name) > 1)
        raise RuntimeError(f"optimizer mapping is incomplete or duplicated: missing={missing}, duplicate={duplicate}")
    return {"groups": groups, "trainable_count": len(trainable), "all_trainable_once": True}


def _class_evidence(value):
    cls = type(value)
    return {"class": f"{cls.__module__}.{cls.__qualname__}", "module": cls.__module__}


def _native_ablation_spec(cfg):
    """Validate and return the declarative native ablation marker.

    Ablation configs intentionally carry the marker outside the model block as
    well as on ``ApexDet.ablation``.  Keeping both copies
    lets a run manifest state its intended comparison while the live model
    remains the authority for the behavior.  This helper validates the YAML
    side; ``_validate_native_ablation_runtime`` validates the constructed
    object after model creation.
    """
    experiment = cfg.yaml_cfg.get("native_ablation_experiment")
    protocol = cfg.yaml_cfg.get("apexdet_training", {}).get("training_protocol")
    head_cfg = cfg.yaml_cfg.get("ApexDet", {}) or {}
    criterion_cfg = cfg.yaml_cfg.get("ApexRayCriterion", {}) or {}
    if protocol == NATIVE_ABLATION_PROTOCOL:
        if not isinstance(experiment, dict):
            raise RuntimeError("native_ablation_s3 requires native_ablation_experiment metadata")
        experiment_id = str(experiment.get("id", ""))
        variant = str(experiment.get("variant", ""))
        if experiment_id not in NATIVE_ABLATION_VARIANTS:
            raise RuntimeError(f"unknown native ablation id: {experiment_id!r}")
        expected_variant = NATIVE_ABLATION_VARIANTS[experiment_id]
        if variant != expected_variant:
            raise RuntimeError(
                f"native ablation {experiment_id} must use variant {expected_variant!r}, got {variant!r}"
            )
        if str(head_cfg.get("ablation", "none")) != variant:
            raise RuntimeError(
                "native_ablation_experiment.variant does not match "
                "ApexDet.ablation"
            )
        if bool(head_cfg.get("wake_obb_enabled", False)):
            raise RuntimeError("native ablations must keep wake_obb_enabled=false")
        if float(criterion_cfg.get("wake_obb_weight", 0.0)) != 0.0:
            raise RuntimeError("native ablations must keep ApexRayCriterion.wake_obb_weight=0")
        if variant == "proposal_free" and bool(criterion_cfg.get("dense_auxiliary_supervision", True)):
            raise RuntimeError("proposal_free requires ApexRayCriterion.dense_auxiliary_supervision=false")
        if variant in {"canonical_initial_arms", "fixed_direction_point"} and not bool(
            criterion_cfg.get("dense_auxiliary_supervision", True)
        ):
            raise RuntimeError(f"{variant} must retain dense auxiliary supervision")
        for split in ("train", "val"):
            dataset_cfg = cfg.yaml_cfg.get(f"{split}_dataloader", {}).get("dataset", {})
            if bool(dataset_cfg.get("enable_wake_obb", False)):
                raise RuntimeError(f"native ablations must keep {split} wake-OBB targets disabled")
        return {"id": experiment_id, "variant": variant}

    # A non-default ablation must never silently run under the standard S3
    # protocol.  An explicit ``none`` marker is allowed for clarity, but the
    # standard config does not need to carry one.
    if isinstance(experiment, dict):
        variant = str(experiment.get("variant", "none"))
        if variant not in {"", "none"} or str(experiment.get("id", "")) not in {"", "none"}:
            raise RuntimeError(
                "non-default native ablation metadata requires training_protocol='native_ablation_s3'"
            )
    configured = str(head_cfg.get("ablation", "none"))
    if configured not in {"", "none"}:
        raise RuntimeError(
            "ApexDet.ablation must be 'none' under the standard native protocol"
        )
    return {"id": "none", "variant": "none"}


def _validate_native_ablation_runtime(model, spec, criterion=None):
    """Check the live model's ablation switch against the YAML protocol."""
    actual = str(getattr(model, "ablation", "none"))
    expected = str(spec["variant"])
    if actual != expected:
        raise RuntimeError(
            f"native ablation runtime mismatch: YAML requests {expected!r}, model built {actual!r}"
        )
    if expected != "none" and not bool(getattr(model, "apex_ray", False)):
        raise RuntimeError("native ablations require a apex_ray model")
    if expected != "none":
        if bool(getattr(model, "wake_obb_enabled", False)):
            raise RuntimeError("native ablation runtime unexpectedly enables the wake-OBB head")
        if criterion is not None and float(getattr(criterion, "wake_obb_weight", 0.0)) != 0.0:
            raise RuntimeError("native ablation runtime unexpectedly enables wake-OBB supervision")
        if expected == "proposal_free":
            if getattr(model, "apex_proposal_head", None) is not None:
                raise RuntimeError("proposal_free runtime must not construct a dense candidate head")
            if getattr(model, "query_projection", None) is not None:
                raise RuntimeError("proposal_free runtime must not construct dense query projection")
            if getattr(model, "learned_query_embed", None) is None:
                raise RuntimeError("proposal_free runtime requires learned_query_embed")
            if criterion is not None and (
                bool(getattr(criterion, "dense_auxiliary_supervision", True))
                or getattr(criterion, "dense_criterion", None) is not None
            ):
                raise RuntimeError("proposal_free runtime must disable dense auxiliary supervision")


def _ablation_component_description(model, spec):
    """Human-readable evidence for the live ablation switch, without YAML guesses."""
    variant = spec["variant"]
    layers = len(model.base_model.decoder.layers)
    candidate = {
        "num_queries": int(model.num_queries),
        "source": "fixed_grid" if variant == "fixed_reference" else "dense_v",
        "selection": "fixed_20_columns_x_15_rows_cell_centers" if variant == "fixed_reference" else "heatmap_3x3_local_peaks_then_global_top300",
        "content": "bilinear_dense_feature_at_candidate_apex_then_query_projection",
        "dense_auxiliary_supervision": "retained",
    }
    if variant == "fixed_reference":
        candidate.update({
            "fixed_grid": {"columns": 20, "rows": 15, "coordinates": "normalized_cell_centers"},
            "initial_rays": "fixed_downward_v_90deg",
            "candidate_scores": "constant_one",
            "candidate_indices": "sentinel_minus_one",
            "heatmap_score_use": "diagnostic_only_not_candidate_selection",
        })
    elif variant == "proposal_free":
        candidate.update({
            "source": "learned_queries_fixed_grid",
            "selection": "fixed_20_columns_x_15_rows_cell_centers",
            "content": "learned_query_embedding_without_image_feature_sampling",
            "dense_auxiliary_supervision": "disabled",
            "fixed_grid": {"columns": 20, "rows": 15, "coordinates": "normalized_cell_centers"},
            "initial_rays": "fixed_downward_v_90deg",
            "candidate_scores": "constant_one_placeholder",
            "candidate_indices": "not_emitted",
            "heatmap_score_use": "no_dense_head_or_heatmap",
        })
    else:
        candidate.update({"top_k": 300, "initial_rays": "dense_prediction"})
        if variant == "canonical_initial_arms":
            candidate["initial_rays"] = "fixed_downward_v_90deg_after_dense_apex_selection"
    sampler_modes = ["rcga"] * layers
    position_modes = ["apex_ray_geometry"] * layers
    if variant == "apex_only":
        sampler_modes[0] = "apex_point"
        position_modes[0] = "apex_only_zero_arm_moments"
    if variant == "apex_point":
        sampler_modes = ["apex_point"] * layers
    if variant == "fixed_direction_point":
        sampler_modes = ["fixed_direction_point"] * layers
    return {
        "candidate": candidate,
        "position_encoding_per_layer": position_modes,
        "sampler_per_layer": sampler_modes,
        "conditioning_v_source": "initial_candidate_v" if variant == "static_feedback" else "previous_layer_prediction_after_layer_zero",
        "apex_regression_reference": "dense_or_fixed_candidate_apex_then_previous_layer_prediction",
        "query_and_v_heads": "updated_each_layer",
    }


def _ablation_run_label(report):
    spec = report.get("native_ablation_experiment") or {"id": "none"}
    experiment_id = str(spec.get("id", "none")).lower()
    return "apexdet_wakeship" if experiment_id == "none" else f"v_native_ablation_{experiment_id}"


def _resolve_output_root(cfg, ablation_spec, explicit_root=None):
    """Choose an isolated output directory without changing baseline defaults."""
    if explicit_root:
        return Path(explicit_root)
    if ablation_spec["id"] != "none":
        configured = cfg.yaml_cfg.get("output_dir")
        if not configured:
            raise RuntimeError("native ablation config must declare an output_dir")
        path = Path(configured)
        return path if path.is_absolute() else (ROOT / path).resolve()
    return ROOT / cfg.yaml_cfg["output_dir"]


def _candidate_diagnostic_semantics(model):
    variant = str(getattr(model, "ablation", "none"))
    fixed = variant in {"fixed_reference", "proposal_free"}
    return {
        "source": ("learned_queries_fixed_grid" if variant == "proposal_free" else "fixed_grid") if fixed else "dense_v",
        "selection": "fixed_20_columns_x_15_rows_cell_centers" if fixed else "heatmap_3x3_local_peaks_then_global_top300",
        "num_candidates": 300,
        "radius_px": 16,
        "rank_meaningful": not fixed,
        "score_semantics": "constant_one_placeholder" if fixed else "dense_heatmap_peak_probability",
    }


def _candidate_endpoint_rank(rank_map, candidate_index, semantics):
    # E1 scores are all one. Sorting them would produce an arbitrary grid
    # ordering that must not be interpreted as a heatmap confidence rank.
    return int(rank_map[candidate_index]) if semantics["rank_meaningful"] else None


def _resolved_active_components(cfg, model, criterion, optimizer, args):
    evaluator = make_direct_vscore_evaluator("v3_joint_gaussian", max_predictions=100)
    decoder = model.base_model.decoder
    sampler = decoder.layers[0].cross_attn.rcga
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]
    ablation_spec = _native_ablation_spec(cfg)
    _validate_native_ablation_runtime(model, ablation_spec, criterion)
    description = _ablation_component_description(model, ablation_spec)
    return {
        "native_ablation_experiment": ablation_spec,
        "evidence_source": "live_runner_objects_and_call_path",
        "model": {**_class_evidence(model), "mode": model.mode},
        "native_decoder": {**_class_evidence(decoder), "layers": len(decoder.layers)},
        "candidate": {
            **_class_evidence(getattr(model, "apex_proposal_head", None) or getattr(model, "learned_query_embed", None)),
            **description["candidate"],
            # Proposal-free queries never pass dense content through a
            # projection, so the effective detach behavior is false even
            # though the shared model attribute remains present for the
            # geometry contract.
            "content_detach": bool(
                getattr(model, "candidate_content_detach", False)
                and ablation_spec["variant"] != "proposal_free"
            ),
        },
        "position_encoding": {**_class_evidence(model.apex_ray_position_embedding), "beta": model.beta, "per_layer": description["position_encoding_per_layer"]},
        "sampler": {**_class_evidence(sampler), "alpha": model.alpha, "ray_extent": model.ray_extent, "per_layer": description["sampler_per_layer"]},
        "reference": {"apex_ref_mode": model.apex_ref_mode, "support_radii": list(model._apex_support_radii), "conditioning_v_source": description["conditioning_v_source"], "apex_regression_reference": description["apex_regression_reference"]},
        "criterion": {
            **_class_evidence(criterion),
            "matcher": _class_evidence(criterion.matcher),
            "matching_basis": getattr(criterion.matcher, "matching_basis", "v"),
            "wake_obb_weight": float(getattr(criterion, "wake_obb_weight", 0.0)),
            "r_fixed": int(getattr(criterion.dense_criterion, "r_fixed", getattr(criterion, "r_fixed", 3))),
            "dense_auxiliary_supervision": bool(getattr(criterion, "dense_auxiliary_supervision", True)),
        },
        "postprocessor": _class_evidence(cfg.postprocessor),
        "evaluator": {
            "active": _class_evidence(evaluator),
            "created_by": "tools.train._full_eval",
            "yaml_residue": cfg.yaml_cfg.get("evaluator"),
        },
        "dataset_loader": {
            "train_dataset": _class_evidence(cfg.train_dataloader.dataset),
            "val_dataset": _class_evidence(cfg.val_dataloader.dataset),
            "loader": _class_evidence(cfg.train_dataloader),
            "native_targets_have_boxes": False,
            "native_targets_have_wake_obbs": bool(getattr(cfg.train_dataloader.dataset, "enable_wake_obb", False)),
            "annotation_files": {
                split: {"path": str(Path(cfg.yaml_cfg[f"{split}_dataloader"]["dataset"]["ann_file"]).resolve()),
                        "sha256": sha256(Path(cfg.yaml_cfg[f"{split}_dataloader"]["dataset"]["ann_file"]))}
                for split in ("train", "val")
            },
        },
        "runtime_overrides": {
            "device": str(args.device), "dtype": args.dtype, "batch_size": args.batch_size,
            "workers": args.workers, "epochs": args.epochs, "seed": args.seed,
            "formal_steps_per_epoch": 547,
        },
        "inactive_or_legacy_fields": [
            {"field": "stock bbox/GIoU/local losses", "status": "inactive", "evidence": _class_evidence(criterion)},
            {"field": "CocoEvaluator", "status": "YAML residue; not consumed by native runner", "evidence": "_full_eval directly constructs DirectVScoreV3Evaluator"},
            {"field": "stock criterion/postprocessor registrations", "status": "not consumed by this runner", "evidence": "resolved criterion/postprocessor objects above"},
        ],
        "optimizer_parameter_groups": groups,
    }


def _reconcile_resume_ledger(path: Path, payload: dict):
    experiment = payload.get("experiment") or {}
    checkpoint_epoch = int(experiment.get("next_epoch", -1))
    checkpoint_updates = int(experiment.get("successful_steps", -1))
    if checkpoint_epoch < 0 or checkpoint_updates < 0:
        raise RuntimeError("resume checkpoint has no committed epoch/update progress")
    formal_steps = int(experiment.get("formal_steps_per_epoch", 547))
    if int(experiment.get("epochs", 0)) >= 8 and checkpoint_updates != checkpoint_epoch * formal_steps:
        raise RuntimeError(
            f"resume checkpoint progress mismatch: epoch={checkpoint_epoch}, updates={checkpoint_updates}, "
            f"expected={checkpoint_epoch * formal_steps}"
        )
    ema_updates = int((experiment.get("ema") or {}).get("updates", -1))
    actual_ema = payload.get("ema")
    if isinstance(actual_ema, dict) and "updates" in actual_ema:
        if int(actual_ema["updates"]) != checkpoint_updates:
            raise RuntimeError("serialized EMA clock differs from checkpoint successful updates")
    if ema_updates >= 0 and ema_updates != checkpoint_updates:
        raise RuntimeError(f"resume EMA clock mismatch: updates={ema_updates}, successful_updates={checkpoint_updates}")
    ledger_path = path.parent / "RUN_STATE.json"
    if not ledger_path.exists():
        return {"status": "legacy_ledger_missing", "checkpoint_updates": checkpoint_updates}
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger_progress = ledger.get("progress", {})
    ledger_updates = int(ledger_progress.get("successful_updates", -1))
    ledger_checkpoint = ledger.get("latest_complete_checkpoint", {})
    if ledger_updates > checkpoint_updates:
        raise RuntimeError(
            f"resume checkpoint is behind RUN_STATE.json: {checkpoint_updates} < {ledger_updates} updates"
        )
    if ledger_updates == checkpoint_updates:
        actual_sha = sha256(path)
        if ledger_checkpoint.get("sha256") != actual_sha:
            raise RuntimeError("resume checkpoint and RUN_STATE.json disagree at the same update clock")
    return {
        "status": "ledger_matches" if ledger_updates == checkpoint_updates else "checkpoint_ahead_of_ledger",
        "checkpoint_updates": checkpoint_updates,
        "ledger_updates": ledger_updates,
        "ledger_path": str(ledger_path.resolve()),
    }


def _accumulate_dfl(total, diagnostics):
    for suffix, row in (diagnostics or {}).items():
        key = str(suffix)
        target = total.setdefault(
            key,
            {"axis_targets": 0, "left_clipped": 0, "right_clipped": 0, "layer_index": row.get("layer_index")},
        )
        for field in ("axis_targets", "left_clipped", "right_clipped"):
            target[field] += int(row.get(field, 0))
        target["clipped_axes"] = target["left_clipped"] + target["right_clipped"]
        target["clip_rate"] = target["clipped_axes"] / max(1, target["axis_targets"])


def _save_checkpoint(path, model, optimizer, ema, scaler, warmup, scheduler, report, rng_state, runtime_contract, criterion=None):
    if bool(getattr(model, "apex_ray", False)):
        # Capture live objects at save time. A startup snapshot alone cannot
        # prove an EMA still has the same ordinary Python attributes.
        actual = _runtime_geometry_contract(model, criterion, ema)
        differences = _contract_differences(runtime_contract, actual)
        if differences:
            raise RuntimeError(f"checkpoint save geometry contract mismatch: {differences}")
        runtime_contract = actual
    payload = {
        "checkpoint_kind": "apexdet_epoch",
        "checkpoint_contract_schema": CHECKPOINT_CONTRACT_SCHEMA,
        "runtime_geometry_contract": runtime_contract,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "scaler": scaler.state_dict(),
        "warmup": warmup.state_dict(),
        "scheduler": scheduler.state_dict(),
        "experiment": report,
        "rng_state": rng_state,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return path


def _load_resume(path, model, criterion, optimizer, ema, scaler, warmup, scheduler, external_contract=None,
                 expected_data_identity=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("checkpoint_kind") != "apexdet_epoch":
        raise RuntimeError("resume checkpoint is not a native S3 checkpoint")
    if expected_data_identity is not None:
        stored_data_identity = (payload.get("experiment") or {}).get("data_identity")
        legacy_formal = stored_data_identity is None and expected_data_identity.get("type") == "native_s3_formal"
        if not legacy_formal and stored_data_identity != expected_data_identity:
            raise RuntimeError("resume checkpoint data identity differs from the active dataset")
    payload["resume_ledger_evidence"] = _reconcile_resume_ledger(Path(path), payload)
    stored_contract = payload.get("runtime_geometry_contract")
    if stored_contract is None:
        if external_contract is None:
            raise RuntimeError(
                "native resume checkpoint has no runtime_geometry_contract; "
                "provide --resume-contract with an explicit, hashable external protocol evidence file"
            )
        # Always bind external evidence to the bytes being resumed, including
        # callers outside the CLI. A bare unbound dictionary is insufficient.
        from apexdet.models.geometry.runtime import _external_native_contract
        external_contract, evidence = _external_native_contract(external_contract, Path(path))
        _validate_checkpoint_contract(external_contract, model, criterion, ema, context="external resume contract")
        payload["resume_contract_evidence"] = evidence
    else:
        _validate_checkpoint_contract(stored_contract, model, criterion, ema, context="checkpoint resume contract")
        if external_contract is not None:
            if _contract_differences(stored_contract, external_contract):
                raise RuntimeError("checkpoint and external resume geometry contracts disagree")
        payload["resume_contract_evidence"] = "checkpoint"
    result = model.load_compatible_state_dict(payload["model"], source="directed")
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"native resume model mismatch: {result}")
    optimizer.load_state_dict(payload["optimizer"])
    if ema is not None:
        ema.load_state_dict(payload["ema"], strict=True)
    scaler.load_state_dict(payload["scaler"])
    warmup.load_state_dict(payload["warmup"])
    scheduler.load_state_dict(payload["scheduler"])
    # Validate the objects after every state has been installed.  This keeps
    # the ordinary Python alpha/beta attributes tied to the loaded model and
    # EMA, rather than only checking the freshly constructed objects.
    expected_contract = stored_contract or external_contract
    _validate_checkpoint_contract(
        expected_contract,
        model,
        criterion,
        ema,
        context="loaded resume contract",
    )
    if ema is not None and int(ema.updates) != int(payload["experiment"]["successful_steps"]):
        raise RuntimeError("loaded EMA clock differs from successful updates")
    if ema is not None and ema.module.base_model.decoder._owner is not ema.module:
        raise RuntimeError("loaded EMA native decoder owner is not the EMA model")
    return payload


def _publish_run_state(
    output: Path,
    *,
    args,
    report: dict,
    checkpoint_path: Path,
    runtime_contract: dict,
    resume_path: str | None,
    resume_contract_evidence=None,
):
    """Publish state only after the complete checkpoint has been installed."""
    committed = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for key in ("next_epoch", "successful_steps", "seed", "epochs", "steps_per_epoch"):
        if committed["experiment"].get(key) != report.get(key):
            raise RuntimeError(f"RUN_STATE report/checkpoint mismatch: {key}")
    _reconcile_resume_ledger(checkpoint_path, committed)
    completed_epoch = int(report["next_epoch"])
    successful_steps = int(report["successful_steps"])
    ema_updates = int((report.get("ema") or {}).get("updates", -1))
    steps_per_epoch = int(report.get("steps_per_epoch", report.get("formal_steps_per_epoch", 547)))
    budget_complete = (
        completed_epoch >= int(args.epochs)
        and successful_steps == int(args.epochs) * steps_per_epoch
        and ema_updates == successful_steps
    )
    numeric_status = "PASS" if _endpoint_evidence_complete(report) else "UNRESOLVED"
    engineering_status = (report.get("engineering_validation") or {}).get("status", "UNVERIFIED")
    complete = budget_complete and numeric_status == "PASS" and engineering_status == "PASS"
    checkpoint_sha = sha256(checkpoint_path)
    ablation_spec = report.get("native_ablation_experiment") or {"id": "none", "variant": "none"}
    protocol = {
        "run_id": f"{_ablation_run_label(report)}_seed{args.seed}",
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "steps_per_epoch": steps_per_epoch,
        "total_successful_updates": int(args.epochs) * steps_per_epoch,
        "source_checkpoint_sha256": report["source_checkpoint_sha256"],
        "config_sha256": report["config_sha256"],
        "source_code_sha256": sha256(Path(__file__).resolve()),
        "runtime_geometry_contract_schema": CHECKPOINT_CONTRACT_SCHEMA,
        "native_ablation_experiment": ablation_spec,
    }
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    resume_events = list(report.get("resume_events", []))
    if resume_path and not any(event.get("source") == resume_path for event in resume_events):
        resume_events.append(
            {
                "type": "resume",
                "source": resume_path,
                "contract_evidence": resume_contract_evidence,
            }
        )
    state = {
        "schema": RUN_STATE_SCHEMA,
        "run_id": protocol["run_id"],
        "status": "COMPLETE" if complete else "BUDGET_COMPLETE" if budget_complete else "RUNNING",
        "budget_complete": budget_complete,
        "engineering_validation": engineering_status,
        "numeric_audit": numeric_status,
        "updated_at_utc": _utc_now(),
        "timezone": "UTC",
        "protocol": {**protocol, "protocol_hash": protocol_hash},
        "runtime_geometry_contract": runtime_contract,
        "latest_complete_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": checkpoint_sha,
        },
        "progress": {
            "completed_epoch": completed_epoch,
            "next_epoch": completed_epoch,
            "epoch_step": 0,
            "steps_per_epoch": int(report["steps_per_epoch"]),
            "successful_updates": successful_steps,
            "ema_updates": ema_updates,
        },
        "resume_events": resume_events,
        "history_note": "LAUNCH_MANIFEST remains an immutable startup snapshot; this file is the post-checkpoint ledger.",
    }
    _atomic_write_json(output / "RUN_STATE.json", state)
    status_prefix = "V_NATIVE_S3" if ablation_spec.get("id") in {None, "", "none"} else f"V_NATIVE_ABLATION_{ablation_spec['id']}"
    status = (
        f"{status_prefix}_{state['status']}\n"
        f"checkpoint={checkpoint_path.name}\n"
        f"completed_epoch={completed_epoch}\n"
        f"successful_updates={successful_steps}\n"
        f"updated_at_utc={state['updated_at_utc']}\n"
    )
    _atomic_write_text(output / "STATUS", status)
    return state


def _endpoint_evidence_complete(report):
    rows = report.get("epoch_rows", [])
    if not rows:
        return False
    for branch in ("eval_raw", "eval_ema"):
        metrics = rows[-1].get(branch) or {}
        expected = (report.get("data_protocol") or {}).get("validation_counts", {})
        expected_counts = (
            int(expected.get("images", 2922)),
            int(expected.get("instances", 3079)),
            int(expected.get("negative_images", 602)),
        )
        if (metrics.get("images"), metrics.get("ground_truth_instances"), metrics.get("negative_images")) != expected_counts:
            return False
        if metrics.get("direct_vscore_version") != "v3_joint_gaussian":
            return False
        for metric_name in ("VAP", "VAP50", "VAP75"):
            metric_value = metrics.get(metric_name)
            if not isinstance(metric_value, (int, float)) or isinstance(metric_value, bool) or not math.isfinite(float(metric_value)):
                return False
        finite_status = metrics.get("finite_status") or {}
        prediction_status = finite_status.get("prediction") or {}
        loss_status = finite_status.get("loss") or {}
        if prediction_status.get("finite") is not True or loss_status.get("finite") is not True:
            return False
    return True


def build_config(device, seed, batch_size, workers, config_path=None):
    overrides = {
        "HGNetv2": {"pretrained": False},
        "device": str(device),
        "seed": seed,
        "train_dataloader": {"total_batch_size": batch_size, "num_workers": workers},
        "val_dataloader": {"total_batch_size": batch_size, "num_workers": workers},
    }
    return YAMLConfig(
        str(config_path or CONFIG),
        **overrides,
    )


def _resolve_data_protocol(cfg):
    """Identify the archived paper splits from their contents after relocation."""
    protocol = cfg.yaml_cfg["data_protocol"]
    identity = {"type": protocol["type"], "step_policy": "full_train_loader", "test_accessed": False}
    for split in ("train", "val"):
        path = Path(cfg.yaml_cfg[f"{split}_dataloader"]["dataset"]["ann_file"])
        digest = sha256(path)
        if digest != protocol["annotation_sha256"][split]:
            raise ValueError(f"{split} annotations differ from the configured WakeShip split: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        annotated = {row["image_id"] for row in data["annotations"]}
        image_ids = {row["id"] for row in data["images"]}
        counts = {
            "images": len(data["images"]),
            "instances": len(data["annotations"]),
            "negative_images": len(image_ids - annotated),
        }
        identity[f"{split}_annotation_sha256"] = digest
        identity.update({f"{split}_{key}": value for key, value in counts.items()})
        if split == "val":
            identity["validation_counts"] = counts
    return identity


def _assert_native_contract(model, outputs):
    decoder = model.base_model.decoder
    if getattr(decoder, "num_denoising", 0) != 0:
        raise RuntimeError("native decoder DN contract is not zero")
    if "dn_meta" in outputs or "dn_outputs" in outputs:
        raise RuntimeError("native output unexpectedly contains denoising metadata")
    if any(key.startswith("pred_bbox") or key.startswith("pred_boxes") for key in outputs):
        raise RuntimeError("native output unexpectedly contains HBB predictions")
    if float(model.alpha) != 1.0 or float(model.beta) != 1.0:
        raise RuntimeError("native geometry is not alpha=1, beta=1")


def _scaler_scale(scaler):
    return float(scaler.get_scale()) if scaler.is_enabled() else 1.0


def _changed_bn_buffers(model, before):
    changed = []
    for name, buffer in model.named_buffers():
        if name in before and ("running_" in name or "num_batches_tracked" in name):
            if not torch.equal(buffer.detach(), before[name]):
                changed.append(name)
    return changed


def _rng_changed(cpu_before, cuda_before, device):
    cpu_changed = not torch.equal(torch.get_rng_state(), cpu_before)
    cuda_changed = False
    if cuda_before is not None and device.type == "cuda":
        cuda_changed = not torch.equal(torch.cuda.get_rng_state(device), cuda_before)
    return cpu_changed, cuda_changed


def _bn_epoch_summary(model, before):
    return {
        "changed_buffer_names": _changed_bn_buffers(model, before),
        "num_batches_tracked": {
            name: {
                "before": int(before[name].item()),
                "after": int(buffer.item()),
                "delta": int(buffer.item() - before[name].item()),
            }
            for name, buffer in model.named_buffers()
            if name in before and "num_batches_tracked" in name
        },
        "gradient_overflow_bn_rollback": False,
    }


def _require_finite_evaluation(output, row, data_protocol=None):
    complete = _endpoint_evidence_complete({"epoch_rows": [row], "data_protocol": data_protocol})
    finite = all(
        status.get("finite") is True
        for branch in ("eval_raw", "eval_ema")
        for status in (row.get(branch) or {}).get("finite_status", {}).values()
    )
    if not complete or not finite:
        _atomic_write_json(Path(output) / "NUMERIC_STOP.json", {"epoch": row["epoch"], "row": row})
        raise RuntimeError(f"formal validation nonfinite/incomplete at epoch={row['epoch']}; protocol unchanged")


def _train_epoch(args, cfg, model, criterion, optimizer, ema, scaler, warmup, scheduler,
                 device, dtype, epoch, success_total, sampler_generator, worker_generator):
    epoch_bn = {
        name: buffer.detach().clone()
        for name, buffer in model.named_buffers()
        if "running_" in name or "num_batches_tracked" in name
    }
    loader = cfg.train_dataloader
    loader.set_epoch(epoch)
    sampler_generator.manual_seed(args.seed + 10000 + epoch)
    worker_generator.manual_seed(args.seed + 20000 + epoch)
    loader.sampler.generator = sampler_generator
    loader.generator = worker_generator
    iterator = iter(loader)
    expected = args.steps_per_epoch if args.steps_per_epoch is not None else len(loader)
    order_digest = hashlib.sha256()
    loss_sums = defaultdict(float)
    dfl_total = {}
    rows = []
    retry_events = []
    overflow_skips = 0
    fp32_forward_retries = 0
    for epoch_step in range(expected):
        samples, targets = next(iterator)
        for target in targets:
            order_digest.update(int(target["image_id"].item()).to_bytes(8, "little", signed=True))
        samples = samples.to(device)
        targets = move_targets(targets, device)
        before = parameter_snapshot(model)
        completed = False
        force_fp32_forward = False
        for attempt in range(args.max_attempts_per_update):
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            buffer_state = {
                name: buffer.detach().clone()
                for name, buffer in model.named_buffers()
            }
            scaler_before = _scaler_scale(scaler)
            optimizer.zero_grad(set_to_none=True)
            model.train()
            if getattr(args, "freeze_backbone_encoder", False):
                keep_frozen_modules_eval(model)
            forward_context = (
                torch.autocast(device_type=device.type, enabled=False)
                if force_fp32_forward
                else autocast_for(device, dtype)
            )
            with forward_context:
                outputs = model(samples, targets=targets)
            _assert_native_contract(model, outputs)
            output_finite = finite_tree(outputs)
            if not output_finite:
                # A forward overflow is not a successful update. Restore
                # train-mode buffers and RNG, then retry this same batch in
                # FP32 so AMP remains the normal path for subsequent steps.
                changed_bn = _changed_bn_buffers(model, buffer_state)
                cpu_rng_changed, cuda_rng_changed = _rng_changed(cpu_rng, cuda_rng, device)
                retry_events.append({
                    "epoch_step": epoch_step,
                    "attempt": attempt + 1,
                    "reason": "forward_output_nonfinite",
                    "bn_buffer_changed_names": changed_bn,
                    "bn_buffer_restored": True,
                    "cpu_rng_changed_before_restore": cpu_rng_changed,
                    "cuda_rng_changed_before_restore": cuda_rng_changed,
                    "rng_restored": True,
                    "scaler_scale_before": scaler_before,
                    "scaler_scale_after": _scaler_scale(scaler),
                    "scaler_state_changed": scaler_before != _scaler_scale(scaler),
                })
                for name, buffer in model.named_buffers():
                    buffer.copy_(buffer_state[name])
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                if not force_fp32_forward:
                    force_fp32_forward = True
                    fp32_forward_retries += 1
                    overflow_skips += 1
                    continue
                raise RuntimeError(f"non-finite native output/loss at epoch={epoch}, step={epoch_step}")
            with torch.autocast(device_type=device.type, enabled=False):
                loss_dict = criterion(
                    outputs,
                    targets,
                    epoch=epoch,
                    step=epoch_step,
                    global_step=success_total,
                )
                loss = sum(loss_dict.values())
            loss_finite = finite_tree(loss_dict) and bool(torch.isfinite(loss))
            if not output_finite or not loss_finite:
                changed_bn = _changed_bn_buffers(model, buffer_state)
                cpu_rng_changed, cuda_rng_changed = _rng_changed(cpu_rng, cuda_rng, device)
                retry_events.append({
                    "epoch_step": epoch_step,
                    "attempt": attempt + 1,
                    "reason": "loss_nonfinite",
                    "bn_buffer_changed_names": changed_bn,
                    "bn_buffer_restored": True,
                    "cpu_rng_changed_before_restore": cpu_rng_changed,
                    "cuda_rng_changed_before_restore": cuda_rng_changed,
                    "rng_restored": True,
                    "scaler_scale_before": scaler_before,
                    "scaler_scale_after": _scaler_scale(scaler),
                    "scaler_state_changed": scaler_before != _scaler_scale(scaler),
                })
                for name, buffer in model.named_buffers():
                    buffer.copy_(buffer_state[name])
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                if not force_fp32_forward:
                    force_fp32_forward = True
                    fp32_forward_retries += 1
                    overflow_skips += 1
                    continue
                raise RuntimeError(f"non-finite native output/loss at epoch={epoch}, step={epoch_step}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            finite, grad_sum, conditioner_grad = finite_grad_stats(model)
            found_inf = _scaler_found_inf(scaler, optimizer) if scaler.is_enabled() else False
            if not finite or found_inf:
                if not scaler.is_enabled():
                    raise RuntimeError(f"non-finite native gradient at epoch={epoch}, step={epoch_step}")
                changed_bn = _changed_bn_buffers(model, buffer_state)
                cpu_rng_changed, cuda_rng_changed = _rng_changed(cpu_rng, cuda_rng, device)
                # Match the normal protocol: an overflow is not a successful
                # update and does not advance EMA, warmup, scheduler or order.
                if found_inf:
                    scaler.step(optimizer)
                scaler.update()
                retry_events.append({
                    "epoch_step": epoch_step,
                    "attempt": attempt + 1,
                    "reason": "gradient_overflow" if found_inf else "gradient_nonfinite",
                    "bn_buffer_changed_names": changed_bn,
                    "bn_buffer_restored": False,
                    "cpu_rng_changed_before_restore": cpu_rng_changed,
                    "cuda_rng_changed_before_restore": cuda_rng_changed,
                    "rng_restored": True,
                    "scaler_scale_before": scaler_before,
                    "scaler_scale_after": _scaler_scale(scaler),
                    "scaler_state_changed": scaler_before != _scaler_scale(scaler),
                })
                overflow_skips += 1
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
                continue
            if cfg.clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            completed = True
            break
        if not completed:
            raise RuntimeError(
                f"native update failed after {args.max_attempts_per_update} attempts "
                f"at epoch={epoch}, step={epoch_step}"
            )
        delta = parameter_delta(model, before)
        if delta <= 0.0:
            raise RuntimeError("native optimizer update changed no trainable parameter")
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)
        warmup.step()
        success_total += 1
        for key, value in loss_dict.items():
            loss_sums[key] += float(value.detach())
        _accumulate_dfl(dfl_total, getattr(criterion, "last_distribution_diagnostics", {}))
        rows.append(
            {
                "successful_step": success_total,
                "epoch_step": epoch_step,
                "loss": float(loss.detach()),
                "grad_sum": float(grad_sum),
                "direction_condition_grad_sum": float(conditioner_grad),
                "alpha": float(model.alpha),
                "beta": float(model.beta),
                "attempts": attempt + 1,
                "fp32_forward_retry": force_fp32_forward,
                "retry_events": [event for event in retry_events if event["epoch_step"] == epoch_step],
                "dfl": getattr(criterion, "last_distribution_diagnostics", {}),
            }
        )
        if (epoch_step + 1) % 50 == 0 or epoch_step + 1 == expected:
            print(json.dumps({
                "phase": "train",
                "epoch": epoch + 1,
                "epoch_step": epoch_step + 1,
                "steps_per_epoch": expected,
                "successful_step": success_total,
                "loss": float(loss.detach()),
            }), flush=True)
    scheduler_called = False
    if warmup.finished():
        scheduler.step()
        scheduler_called = True
    return {
        "epoch": epoch + 1,
        "successful_steps": success_total,
        "steps": expected,
        "overflow_skips": overflow_skips,
        "fp32_forward_retries": fp32_forward_retries,
        "loss_mean": {key: value / max(1, expected) for key, value in loss_sums.items()},
        "rows": rows,
        "retry_events": retry_events,
        "image_order_sha256": order_digest.hexdigest(),
        "dfl_cumulative": dfl_total,
        "warmup_last_step": int(warmup.last_step),
        "warmup_finished": bool(warmup.finished()),
        "scheduler_last_epoch": int(scheduler.last_epoch),
        "scheduler_called": scheduler_called,
        "optimizer_state_finite": optimizer_state_finite(optimizer),
        "model_parameters_finite": _finite_parameters(model),
        "ema_parameters_finite": ema is None or _finite_parameters(ema.module),
        "ema_updates": int(ema.updates) if ema is not None else 0,
        "bn_buffers": _bn_epoch_summary(model, epoch_bn),
    }


def _arm_error_degrees(predicted, target):
    angles = torch.stack(
        [directed_angle_error(predicted[i], target[j]) for i in range(2) for j in range(2)]
    ).reshape(2, 2)
    identity = angles[0, 0] + angles[1, 1]
    swapped = angles[0, 1] + angles[1, 0]
    return float(torch.rad2deg(torch.minimum(identity, swapped) / 2.0))


def _percentiles(values):
    if not values:
        return {"p50": None, "p90": None, "count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "count": int(array.size),
    }


def _subset_target(target, keep):
    result = {}
    for key, value in target.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == target["labels"].shape[0]:
            result[key] = value[keep]
        else:
            result[key] = value
    result["apex_normalized"] = False
    return result


def _native_size_reporting_metadata():
    """Return independent size metadata without adding boxes to native targets."""
    source = ROOT / "data/WakeShip/size_groups.json"
    if not source.exists():
        return {
            "status": "unavailable",
            "reason": "reporting-only size source is missing",
            "bbox_role": "reporting_only",
        }
    data = json.loads(source.read_text(encoding="utf-8"))
    return {
        "status": "metadata_only",
        "reason": "native targets omit boxes; per-instance predictions are required for group VAP",
        "bbox_role": data.get("bbox_role", "reporting_only"),
        "source_path": str(source),
        "source_sha256": sha256(source),
        "coordinate_definition": data.get("coordinate_definition"),
        "thresholds_640_px": data.get("thresholds_640_px"),
        "group_counts": {
            name: row.get("count")
            for name, row in (data.get("groups") or {}).items()
        },
        "metrics_available": False,
    }


@torch.no_grad()
def _full_eval(cfg, model, criterion, device, dtype, max_batches=None, endpoint_path=None):
    """Full formal evaluation plus native candidate/layer diagnostics in one pass."""
    candidate_semantics = _candidate_diagnostic_semantics(model)
    model.eval()
    criterion.eval()
    amp = device.type == "cuda" and dtype == torch.float16
    evaluator = make_direct_vscore_evaluator("v3_joint_gaussian", max_predictions=100)
    layer_apex = defaultdict(list)
    layer_arm = defaultdict(list)
    dfl_total = {}
    grouped_sums = defaultdict(float)
    component_sums = defaultdict(float)
    loss_batches = 0
    total_gt = recalled = 0
    duplicate_gt = duplicate_total = 0
    negative_fp03 = negative_images_fp03 = 0
    endpoint_rows = []
    finite_status = {name: _finite_summary({}) for name in (
        "model_output", "decode", "postprocessor", "prediction", "criterion_input", "loss", "evaluator_input", "evaluator"
    )}
    for batch_index, (samples, targets) in enumerate(cfg.val_dataloader):
        if max_batches is not None and batch_index >= max_batches:
            break
        targets_device = move_targets(targets, device)
        samples_device = samples.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outputs = model(samples_device)
        image_ids = [int(target["image_id"]) for target in targets_device]
        output_status = _finite_summary(outputs, batch_index=batch_index, image_ids=image_ids)
        _merge_finite_summary(finite_status["model_output"], output_status, batch_index=batch_index, image_ids=image_ids)
        decoded = {key: value for key, value in outputs.items() if key in ("pred_apex", "pred_rays", "pred_logits")}
        _merge_finite_summary(finite_status["decode"], _finite_summary(decoded, batch_index=batch_index, image_ids=image_ids), batch_index=batch_index, image_ids=image_ids)
        original_sizes = torch.stack([target["orig_size"] for target in targets_device]).to(device)
        predictions = cfg.postprocessor(outputs, original_sizes)
        prediction_status = _finite_summary(predictions, batch_index=batch_index, image_ids=image_ids)
        _merge_finite_summary(finite_status["postprocessor"], prediction_status, batch_index=batch_index, image_ids=image_ids)
        _merge_finite_summary(finite_status["prediction"], prediction_status, batch_index=batch_index, image_ids=image_ids)
        _merge_finite_summary(finite_status["evaluator_input"], prediction_status, batch_index=batch_index, image_ids=image_ids)
        evaluator.update(predictions, targets_device)
        loss_outputs = validation_loss_forward(model, samples_device, device, amp)
        _merge_finite_summary(finite_status["criterion_input"], _finite_summary(loss_outputs, batch_index=batch_index, image_ids=image_ids), batch_index=batch_index, image_ids=image_ids)
        with torch.autocast(device_type=device.type, enabled=False):
            loss_dict = criterion(loss_outputs, targets_device, epoch=0, step=0, global_step=0)
        _merge_finite_summary(finite_status["loss"], _finite_summary(loss_dict), batch_index=batch_index, image_ids=image_ids)
        grouped = grouped_loss_values(loss_dict)
        for key, value in grouped.items():
            grouped_sums[key] += value
        for key, value in loss_dict.items():
            component_sums[key] += float(value.detach())
        loss_batches += 1
        _accumulate_dfl(dfl_total, getattr(criterion, "last_distribution_diagnostics", {}))
        layers = list(loss_outputs.get("aux_outputs", [])) + [loss_outputs]
        for layer_index, layer_output in enumerate(layers):
            indices = criterion.matcher(layer_output, targets_device)["indices"]
            layer_key = str(layer_index + 1)
            for batch_row, (source, target_index) in enumerate(indices):
                if len(source) == 0:
                    continue
                source = source.to(device)
                target_index = target_index.to(device)
                pred_apex = layer_output["pred_apex"][batch_row, source]
                target_apex = targets_device[batch_row]["apex"][target_index]
                if not targets_device[batch_row].get("apex_normalized", False):
                    size = targets_device[batch_row]["orig_size"].to(device=device, dtype=pred_apex.dtype)
                    target_apex = target_apex / size
                size = targets_device[batch_row]["orig_size"].to(device=device, dtype=pred_apex.dtype)
                apex_errors = ((pred_apex - target_apex) * size).norm(dim=-1)
                layer_apex[layer_key].extend(float(value) for value in apex_errors.detach().cpu())
                for pred_arm, target_arm, target_id in zip(
                    layer_output["pred_rays"][batch_row, source],
                    targets_device[batch_row]["rays"][target_index],
                    target_index,
                ):
                    angle = _arm_error_degrees(pred_arm, target_arm)
                    layer_arm[layer_key].append(angle)
        for row, (target, prediction, candidate_apex, candidate_scores) in enumerate(
            zip(targets_device, predictions, outputs["candidate_apex"], outputs["candidate_scores"])
        ):
            gt = target["apex"]
            size = target["orig_size"].to(device=device, dtype=gt.dtype)
            gt_px = gt * size if target.get("apex_normalized", False) else gt
            candidate_px = candidate_apex[:, :300] * size if candidate_apex.shape[-1] == 2 else candidate_apex[:, :300]
            candidate_scores = candidate_scores[:300]
            total_gt += int(len(gt_px))
            if len(gt_px) and len(candidate_px):
                distances = torch.cdist(gt_px.float(), candidate_px.float())
                min_dist, min_index = distances.min(dim=1)
                recalled += int((min_dist <= 16.0).sum())
                order = candidate_scores.argsort(descending=True)
                rank_map = torch.empty_like(order)
                rank_map[order] = torch.arange(1, len(order) + 1, device=order.device)
                for gt_index, (distance, candidate_index) in enumerate(zip(min_dist, min_index)):
                    endpoint_rows.append({
                        "image_id": int(target["image_id"]),
                        "gt_index": int(gt_index),
                        "candidate_distance_px": float(distance),
                        "candidate_rank": _candidate_endpoint_rank(rank_map, candidate_index, candidate_semantics),
                        "candidate_score": float(candidate_scores[candidate_index]),
                        "candidate_selection": candidate_semantics["selection"],
                        "candidate_rank_meaningful": candidate_semantics["rank_meaningful"],
                    })
            scores = prediction["scores"]
            pred_apex_px = prediction["apex"]
            keep = scores >= 0.3
            if len(gt_px):
                close = torch.cdist(gt_px.float(), pred_apex_px.float()) if len(pred_apex_px) else torch.empty((len(gt_px), 0))
                counts = (close[:, keep] <= 16.0).sum(dim=1) if keep.any() else torch.zeros(len(gt_px), dtype=torch.int64)
                duplicate_gt += int((counts > 1).sum())
                duplicate_total += int(len(gt_px))
            else:
                negative_fp03 += int(keep.sum())
                negative_images_fp03 += int(keep.any())
    metrics = evaluator.summarize()
    metrics["apex_localization"] = evaluate_apex_records(
        evaluator.records, radii_px=(8.0, 16.0), confidence_threshold=0.3,
    )
    _merge_finite_summary(finite_status["evaluator"], _finite_summary(metrics))
    metrics["candidate_recall_top300_r16_px"] = {
        "recalled_gt": recalled, "total_gt": total_gt, "recall": recalled / max(1, total_gt)
    }
    metrics["candidate_diagnostic_semantics"] = candidate_semantics
    if candidate_semantics["source"] in {"fixed_grid", "learned_queries_fixed_grid"}:
        # Keep the historical field above for consumers shared with standard
        # S3, while reporting E1's actual selection mechanism explicitly.
        metrics["candidate_fixed_grid_coverage_r16_px"] = {
            "recalled_gt": recalled, "total_gt": total_gt, "coverage": recalled / max(1, total_gt),
            "columns": 20, "rows": 15, "positions": "normalized_cell_centers",
        }
    metrics["validation_loss"] = {
        "batches": loss_batches,
        **{key: value / max(1, loss_batches) for key, value in grouped_sums.items()},
        "components": {key: value / max(1, loss_batches) for key, value in component_sums.items()},
    }
    metrics["layer_diagnostics"] = {
        key: {"apex_error_px": _percentiles(layer_apex[key]), "arm_error_degrees": _percentiles(layer_arm[key])}
        for key in sorted(layer_apex, key=lambda value: int(value))
    }
    metrics["dfl_cumulative"] = dfl_total
    metrics["duplicate_rate"] = {
        "duplicate_gt": duplicate_gt, "total_gt": duplicate_total,
        "rate": duplicate_gt / max(1, duplicate_total), "score_threshold": 0.3, "radius_px": 16,
    }
    metrics["negative_false_positives_score_ge_0.3"] = {
        "predictions": negative_fp03, "images": negative_images_fp03,
    }
    if cfg.yaml_cfg.get("data_protocol", {}).get("type") in {
        "wakeship_table1", "wakeship_mixed", "swim_full_native_v_wake_obb", "portable_v_native",
    }:
        metrics["size_diagnostics"] = {
            "status": "unavailable",
            "reason": "historical S3 size groups do not apply to the supplied annotations",
            "metrics_available": False,
        }
    else:
        metrics["size_diagnostics"] = _native_size_reporting_metadata()
    metrics["finite_status"] = finite_status
    metrics["prediction_finite"] = bool(finite_status["prediction"]["finite"])
    metrics["loss_finite"] = bool(finite_status["loss"]["finite"])
    if endpoint_path:
        Path(endpoint_path).write_text(json.dumps(_jsonable(endpoint_rows), indent=2) + "\n", encoding="utf-8")
    return metrics


def run(args):
    seed_everything(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    eval_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(
        getattr(args, "eval_dtype", None), dtype
    )
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    config_path = Path(getattr(args, "config", None) or CONFIG).resolve()
    cfg = build_config(device, args.seed, args.batch_size, args.workers, config_path=config_path)
    training_protocol = cfg.yaml_cfg.get("apexdet_training", {}).get("training_protocol")
    ablation_spec = _native_ablation_spec(cfg)
    allowed_protocols = {
        "native_s3", "task33_strict_common_subset", "wakeship_mixed", "wakeship_table1",
        "swim_full_native_v_wake_obb", NATIVE_ABLATION_PROTOCOL,
    }
    if training_protocol not in allowed_protocols:
        raise RuntimeError("native S3 config protocol marker is missing or unsupported")
    if training_protocol == NATIVE_ABLATION_PROTOCOL and ablation_spec["id"] == "none":
        raise RuntimeError("native_ablation_s3 requires a registered native ablation experiment")
    if training_protocol != NATIVE_ABLATION_PROTOCOL and ablation_spec["id"] != "none":
        raise RuntimeError("non-default native ablation cannot use the standard training protocol")
    data_identity = _resolve_data_protocol(cfg)
    if training_protocol == "task33_strict_common_subset" and data_identity["type"] != training_protocol:
        raise RuntimeError("Task33 training marker does not match its data protocol")
    if training_protocol in {"wakeship_table1", "wakeship_mixed"} and data_identity["type"] != training_protocol:
        raise RuntimeError("WakeShip training marker does not match its data protocol")
    if training_protocol == "swim_full_native_v_wake_obb" and data_identity["type"] != training_protocol:
        raise RuntimeError("full SWIM wake-OBB training marker does not match its data protocol")
    model = cfg.model.to(device)
    source_sha = sha256(Path(args.checkpoint).resolve())
    if source_sha != EXPECTED_SOURCE_SHA:
        raise RuntimeError(f"Apex-DR source SHA mismatch: {source_sha}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError("stock checkpoint must contain a model state dict")
    result = model.load_compatible_state_dict(checkpoint["model"], source="stock")
    if result.unexpected_keys:
        raise RuntimeError(f"native Apex-DR load has unexpected tensors: {result.unexpected_keys}")
    init_report = model.last_checkpoint_load_report
    if getattr(model, "mode", None) != "apex_ray":
        raise RuntimeError("native S3 entry built a non-native model")
    _validate_native_ablation_runtime(model, ablation_spec)
    frozen_counts = {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "frozen": sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad),
        "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "frozen_bn_eval": 0,
    }
    args.freeze_backbone_encoder = False
    criterion = cfg.criterion.to(device)
    _validate_native_ablation_runtime(model, ablation_spec, criterion)
    optimizer = cfg.optimizer
    warmup = cfg.lr_warmup_scheduler
    scheduler = cfg.lr_scheduler
    ema = cfg.ema.to(device) if cfg.ema is not None else ModelEMA(model, decay=0.9999, warmups=1000).to(device)
    runtime_contract = _runtime_geometry_contract(model, criterion, ema)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    optimizer_report = _optimizer_map(model, optimizer)
    expected_steps = len(cfg.train_dataloader)
    active_components = _resolved_active_components(cfg, model, criterion, optimizer, args)
    active_components["runtime_overrides"]["formal_steps_per_epoch"] = expected_steps
    if data_identity["type"] == "native_s3_formal":
        expected_for_batch = 8766 // args.batch_size
    else:
        expected_for_batch = data_identity["train_images"] // args.batch_size
    if expected_steps != expected_for_batch:
        raise RuntimeError(
            f"train loader has {expected_steps} steps, expected {expected_for_batch} "
            f"for batch size {args.batch_size}"
        )
    formal_protocol = data_identity["type"] == "native_s3_formal"
    if args.epochs >= 8 and args.batch_size != 16:
        raise RuntimeError("formal native experiments require batch size 16")
    steps_per_epoch = args.steps_per_epoch
    if steps_per_epoch is None:
        steps_per_epoch = expected_steps if args.epochs >= 8 else 2
    args.steps_per_epoch = steps_per_epoch
    if args.epochs >= 8 and not args.allow_formal:
        raise RuntimeError("formal native S3 requires explicit --allow-formal")
    if args.epochs >= 8 and formal_protocol and steps_per_epoch != 547:
        raise RuntimeError("formal native S3 requires 547 successful updates per epoch")
    if args.epochs >= 8 and not formal_protocol and steps_per_epoch != expected_steps:
        raise RuntimeError("formal dataset runs require the complete training loader every epoch")
    if steps_per_epoch > expected_steps:
        raise RuntimeError("steps-per-epoch exceeds the training loader")
    output = _resolve_output_root(cfg, ablation_spec, args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output / "RESOLVED_ACTIVE_COMPONENTS.json", active_components)
    _atomic_write_json(
        output / "EFFECTIVE_CONFIG.json",
        {"yaml": _jsonable(cfg.yaml_cfg), "resolved_active_components": active_components},
    )
    sampler_generator = torch.Generator()
    worker_generator = torch.Generator()
    start_epoch = 0
    success_total = 0
    epoch_rows = []
    resume_events = []
    resume_path = None
    payload = {}
    resume_contract_evidence = None
    external_contract = None
    if args.resume_contract:
        external_contract, resume_contract_evidence = _load_external_contract(
            Path(args.resume_contract), Path(args.resume) if args.resume else None
        )
    if args.resume:
        payload = _load_resume(
            Path(args.resume),
            model,
            criterion,
            optimizer,
            ema,
            scaler,
            warmup,
            scheduler,
            external_contract=external_contract,
            expected_data_identity=data_identity,
        )
        previous = payload["experiment"]
        start_epoch = int(previous["next_epoch"])
        success_total = int(previous["successful_steps"])
        epoch_rows = list(previous.get("epoch_rows", []))
        _restore_rng(payload["rng_state"], sampler_generator, worker_generator)
        resume_path = str(Path(args.resume).resolve())
        resume_events = list(previous.get("resume_events", []))
        resume_events.append(
            {
                "type": "resume",
                "source": resume_path,
                "completed_epoch": start_epoch,
                "successful_updates": success_total,
                "contract_evidence": resume_contract_evidence or payload.get("resume_contract_evidence"),
                "ledger_reconciliation": payload.get("resume_ledger_evidence"),
            }
        )
        previous["resume_events"] = resume_events
        ledger_status = (payload.get("resume_ledger_evidence") or {}).get("status")
        if ledger_status != "ledger_matches":
            _publish_run_state(
                output,
                args=args,
                report=previous,
                checkpoint_path=Path(args.resume),
                runtime_contract=runtime_contract,
                resume_path=resume_path,
                resume_contract_evidence=resume_contract_evidence or payload.get("resume_contract_evidence"),
            )
    if start_epoch == 0:
        print(json.dumps({"phase": "evaluation_start", "epoch": 0, "batches": None if args.epochs >= 8 else args.eval_batches}), flush=True)
        step0_raw = _full_eval(
            cfg, model, criterion, device, eval_dtype,
            max_batches=None if args.epochs >= 8 else args.eval_batches,
        )
        step0_ema = _full_eval(
            cfg, ema.module if ema is not None else model, criterion, device, eval_dtype,
            max_batches=None if args.epochs >= 8 else args.eval_batches,
            endpoint_path=output / "step0000_ema_per_gt.json" if args.epochs >= 8 else None,
        )
        print(json.dumps({"phase": "evaluation_end", "epoch": 0, "raw_images": step0_raw.get("images"), "ema_images": step0_ema.get("images")}), flush=True)
        epoch_rows.append({"epoch": 0, "successful_steps": 0, "eval_raw": step0_raw, "eval_ema": step0_ema})
        (output / "step0000_metrics.json").write_text(
            json.dumps(_jsonable({"raw": step0_raw, "ema": step0_ema}), indent=2) + "\n",
            encoding="utf-8",
        )
        if getattr(args, "require_finite_eval", False):
            _require_finite_evaluation(output, epoch_rows[-1], data_protocol=data_identity)
    for epoch in range(start_epoch, args.epochs):
        row = _train_epoch(
            args,
            cfg,
            model,
            criterion,
            optimizer,
            ema,
            scaler,
            warmup,
            scheduler,
            device,
            dtype,
            epoch,
            success_total,
            sampler_generator,
            worker_generator,
        )
        success_total = row["successful_steps"]
        eval_batches = None if args.epochs >= 8 else args.eval_batches
        if eval_batches is None or eval_batches > 0:
            print(json.dumps({"phase": "evaluation_start", "epoch": epoch + 1, "batches": eval_batches}), flush=True)
            row["eval_raw"] = _full_eval(cfg, model, criterion, device, eval_dtype, eval_batches)
            row["eval_ema"] = _full_eval(
                cfg,
                ema.module if ema is not None else model,
                criterion,
                device,
                eval_dtype,
                eval_batches,
                endpoint_path=output / "final_ema_per_gt.json" if epoch == args.epochs - 1 and args.epochs >= 8 else None,
            )
            print(json.dumps({
                "phase": "evaluation_end", "epoch": epoch + 1,
                "raw_images": row["eval_raw"].get("images"), "ema_images": row["eval_ema"].get("images"),
            }), flush=True)
            row["eval"] = row["eval_ema"]
        else:
            row["eval_raw"] = row["eval_ema"] = row["eval"] = None
        epoch_rows.append(row)
        if getattr(args, "require_finite_eval", False):
            _require_finite_evaluation(output, row, data_protocol=data_identity)
        report = {
            "runner": _ablation_run_label({"native_ablation_experiment": ablation_spec}),
            "training_protocol": training_protocol,
            "native_ablation_experiment": ablation_spec,
            "next_epoch": epoch + 1,
            "successful_steps": success_total,
            "steps_per_epoch": steps_per_epoch,
            "loader_steps_per_epoch": expected_steps,
            "formal_steps_per_epoch": expected_steps if not formal_protocol else 547,
            "actual_batch_size": args.batch_size,
            "epochs": args.epochs,
            "seed": args.seed,
            "dtype": str(dtype),
            "evaluation_dtype": str(eval_dtype),
            "model_selection": (
                "final-epoch EMA at the common training budget; no validation-best selection"
                if data_identity["type"] in {
                    "task33_strict_common_subset", "wakeship_mixed",
                    "swim_full_native_v_wake_obb", "portable_v_native",
                }
                else "maximum full-val EMA VAP in evaluation_dtype; exact ties choose earlier epoch"
            ),
            "source_checkpoint": str(Path(args.checkpoint).resolve()),
            "source_checkpoint_sha256": source_sha,
            "config_path": str(config_path),
            "config_sha256": sha256(config_path),
            "wake_obb_experiment": _jsonable(cfg.yaml_cfg.get("wake_obb_experiment")),
            "data_identity": data_identity,
            "resume_checkpoint": resume_path,
            "resume_contract_evidence": resume_contract_evidence or payload.get("resume_contract_evidence"),
            "resume_ledger_evidence": payload.get("resume_ledger_evidence"),
            "resume_events": resume_events,
            "initialization": {"source": "stock COCO D-FINE-S", **_jsonable(init_report)},
            "native_contract": runtime_contract["model"],
            "runtime_geometry_contract": runtime_contract,
            "resolved_active_components": active_components,
            "data_protocol": {
                **data_identity,
                "full_validation": "v3_joint_gaussian, num_top_queries=100, max_predictions=100",
                "apex_localization": "apex_point_eval.v1; original-image radii=8,16 pixels; score>=0.3 for operating-point precision/recall; max_predictions=100",
                "comparison_endpoint": (
                    "maximum full-validation EMA VAP" if training_protocol == "wakeship_table1"
                    else "final-epoch EMA at the common training budget"
                ),
                "candidate_recall": (
                    "fixed 20x15 V-reference grid coverage, radius=16 original-image pixels; constant placeholder scores carry no rank"
                    if ablation_spec["variant"] == "fixed_reference"
                    else "top-300, radius=16 original-image pixels"
                ),
            },
            "freeze": frozen_counts,
            "optimizer_mapping": optimizer_report,
            "effective_yaml": _jsonable(cfg.yaml_cfg),
            "resolved_active_components": active_components,
            "warmup": {"class": type(warmup).__name__, "last_step": int(warmup.last_step), "duration": int(warmup.warmup_duration)},
            "scheduler": {"class": type(scheduler).__name__, "last_epoch": int(scheduler.last_epoch), "milestones": sorted(int(value) for value in scheduler.milestones)},
            "ema": {"class": type(ema).__name__, "decay": float(ema.decay), "warmups": int(ema.warmups), "updates": int(ema.updates), "decoder_owner_ok": ema.module.base_model.decoder._owner is ema.module},
            "epoch_rows": epoch_rows,
            "next_epoch": epoch + 1,
            "retained_unused_modules": ["base_model.decoder.enc_output"],
            "legacy_difference": "native has no HBB auxiliary branch, no 411-step HBB-to-V transition, and no DN metadata",
        }
        checkpoint_path = _save_checkpoint(
            output / f"checkpoint_epoch{epoch + 1:03d}.pth",
            model,
            optimizer,
            ema,
            scaler,
            warmup,
            scheduler,
            report,
            _capture_rng(sampler_generator, worker_generator),
            runtime_contract,
            criterion=criterion,
        )
        # Keep a tensor-only inference export separate from the resumable checkpoint.
        if training_protocol in {"wakeship_table1", "wakeship_mixed"}:
            selected = epoch + 1
            if training_protocol == "wakeship_table1":
                candidates = [r for r in epoch_rows if r["epoch"] > 0 and r.get("eval_ema")
                              and math.isfinite(r["eval_ema"]["VAP"])]
                selected = max(candidates, key=lambda r: r["eval_ema"]["VAP"])["epoch"] if candidates else None
            if selected == epoch + 1:
                temporary = output / "ema.pth.tmp"
                torch.save(ema.module.state_dict(), temporary)
                os.replace(temporary, output / "ema.pth")
            report["inference_ema_epoch"] = selected
        report["checkpoint"] = {"path": str(checkpoint_path), "sha256": sha256(checkpoint_path)}
        _atomic_write_json(output / "epoch_progress.json", report)
        _publish_run_state(
            output,
            args=args,
            report=report,
            checkpoint_path=checkpoint_path,
            runtime_contract=runtime_contract,
            resume_path=resume_path,
            resume_contract_evidence=resume_contract_evidence,
        )
        print(json.dumps({"epoch": epoch + 1, "successful_steps": success_total, "checkpoint": str(checkpoint_path)}), flush=True)
    final = {
        "runner": _ablation_run_label({"native_ablation_experiment": ablation_spec}),
        "output_root": str(output.resolve()),
        "native_ablation_experiment": ablation_spec,
        "successful_steps": success_total,
        "epochs": args.epochs,
        "steps_per_epoch": steps_per_epoch,
        "loader_steps_per_epoch": expected_steps,
        "formal_steps_per_epoch": expected_steps if not formal_protocol else 547,
        "formal_run_started": args.epochs >= 8,
        "source_checkpoint_sha256": source_sha,
        "data_identity": data_identity,
        "epoch_rows": epoch_rows,
        "retry_semantics": {
            "forward_nonfinite": "restore buffers and RNG, then retry same update with FP32",
            "gradient_overflow": "restore RNG only; scaler updates; BN buffers are retained per historical protocol",
            "failed_attempts_advance_success_clock": False,
            "failed_attempts_advance_ema": False,
            "failed_attempts_advance_warmup": False,
            "failed_attempts_advance_scheduler": False,
        },
    }
    (output / "smoke_report.json").write_text(json.dumps(_jsonable(final), indent=2) + "\n", encoding="utf-8")
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG), help="ApexDet configuration")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument(
        "--output-root",
        default=None,
        help="output directory; defaults to the configured output directory",
    )
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--eval-dtype", choices=["float32", "float16", "bfloat16"], default=None)
    parser.add_argument("--require-finite-eval", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("--max-attempts-per-update", type=int, default=16)
    parser.add_argument("--resume")
    parser.add_argument(
        "--resume-contract",
        help="explicit external runtime contract evidence for legacy native checkpoints without metadata",
    )
    parser.add_argument("--allow-formal", action="store_true")
    args = parser.parse_args()
    if args.resume_contract and not args.resume:
        raise ValueError("--resume-contract requires --resume")
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        raise ValueError("steps-per-epoch must be positive")
    result = run(args)
    print(json.dumps(_jsonable(result), indent=2))


if __name__ == "__main__":
    main()
