"""Extract Table 1 EMA tensors and migrate complete module path components."""
import argparse
import hashlib
from pathlib import Path

import torch


TABLE1_SHA256 = "e8de42a03b1393fa4166f43447fa7b5e3d69596630ad178f692f552e59c42087"
MODULE_NAMES = {
    "candidate_head": "apex_proposal_head",
    "candidate_query_projection": "query_projection",
    "position_head": "apex_ray_position_embedding",
    "directed_sampler": "rcga",
    "direction_condition": "ray_conditioner",
    "arm_heads": "ray_heads",
    "arm_head": "ray_head",
}


def extract_table1_ema(checkpoint):
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != TABLE1_SHA256:
            raise ValueError("Expected the original WakeShip Table 1 epoch-106 checkpoint")
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=False)
    renamed = {}
    for name, tensor in payload["ema"]["module"].items():
        key = ".".join(MODULE_NAMES.get(part, part) for part in name.split("."))
        if key in renamed or not torch.is_tensor(tensor):
            raise ValueError(f"Unexpected EMA entry {name!r}")
        renamed[key] = tensor
    return renamed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    weights = extract_table1_ema(args.checkpoint)
    with args.destination.open("xb") as stream:
        torch.save(weights, stream)
