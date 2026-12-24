"""Runtime helpers, provenance and weight loading for Dense CenterV."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def move_targets(targets, device):
    return [{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in targets]


def atomic_torch_save(value, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp"); torch.save(value, tmp); tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def load_backbone_encoder_weights(model, checkpoint_path):
    """Shape-match only HGNetv2/HybridEncoder keys; decoder/SWIM keys cannot enter."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = ckpt.get("ema", {}).get("module", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    if not isinstance(source, dict): raise TypeError("checkpoint state is not a mapping")
    dst = model.state_dict(); matched, used, mismatch = {}, set(), []
    allowed = ("backbone.", "encoder.")
    for dk, dv in dst.items():
        if not dk.startswith(allowed): continue
        candidates = [dk, dk.replace("backbone.", ""), dk.replace("encoder.", "")]
        for sk in candidates:
            if sk in source:
                if tuple(source[sk].shape) == tuple(dv.shape): matched[dk] = source[sk]; used.add(sk)
                else: mismatch.append({"destination": dk, "source": sk, "destination_shape": list(dv.shape), "source_shape": list(source[sk].shape)})
                break
    inc = model.load_state_dict(matched, strict=False)
    report = {"checkpoint": str(Path(checkpoint_path).resolve()), "checkpoint_sha256": sha256(checkpoint_path),
              "matched": sorted(matched), "matched_tensors": len(matched), "missing": list(inc.missing_keys),
              "unexpected": sorted(set(source) - used), "shape_mismatch": mismatch,
              "hard_check_backbone": any(k.startswith("backbone.") for k in matched),
              "hard_check_encoder": any(k.startswith("encoder.") for k in matched),
              "forbidden_decoder_loaded": any(k.startswith("decoder.") for k in matched)}
    if not report["hard_check_backbone"] or not report["hard_check_encoder"] or report["forbidden_decoder_loaded"]:
        raise RuntimeError("pretrained backbone/encoder hard check failed")
    return report


def environment_report():
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
