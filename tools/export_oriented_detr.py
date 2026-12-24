"""Export Table 1 OBB predictions in the upstream Oriented-DETR environment."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF


SHA256 = "d0ac947c7b1600da15fec66e47af1ee3dad1f843f15c0189b9ff3032c716bb36"


def load_model(repo, weights):
    # The reference PyTorch 1.12 environment predates weights_only loading.
    with weights.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != SHA256:
            raise ValueError("Expected the released Oriented-DETR epoch-45 checkpoint")
    sys.path.insert(0, str(repo.resolve()))
    from models import build_dino
    from util.slconfig import SLConfig

    config = repo / "config/dota/4scale_res50_ss_dota.py"
    settings = SLConfig.fromfile(str(config.resolve()))._cfg_dict.to_dict()
    settings.update(num_classes=1, ignore_cls=[], img_size=768, mosaic_border=[-384, -384],
                    batch_size=1, device="cuda", amp=False, use_ema=False)
    model, _, _ = build_dino(argparse.Namespace(**settings))
    model.load_state_dict(torch.load(str(weights), map_location="cpu")["model"], strict=True)
    return model.cuda().eval()


def polygons_from_queries(points, angles):
    """Project the point set onto four orthogonal axes of the predicted box."""
    degrees = angles.sigmoid().argmax(-1).float()[:, None]
    theta = (degrees + points.new_tensor([0, 90, 180, 270])) * math.pi / 180
    direction = torch.stack((theta.sin(), -theta.cos()), dim=-1)
    center = points.mean(dim=1)
    projection = ((points - center[:, None, :])[:, None, :, :] *
                  direction[:, :, None, :]).sum(-1)
    axis = projection.max(dim=-1).values[..., None] * direction
    return center[:, None] + axis + axis.roll(-1, dims=1)


@torch.no_grad()
def detect(model, image_path, width, height):
    image = cv2.imread(str(image_path))
    if image is None or image.shape[:2] != (height, width):
        raise ValueError(f"Missing image or wrong dimensions: {image_path}")
    length = max(height, width)
    w, h = int(768 / length * width), int(768 / length * height)
    canvas = np.zeros((768, 768, 3), dtype=np.uint8)
    canvas[:h, :w] = cv2.resize(image, (w, h))
    rgb = np.ascontiguousarray(canvas.transpose(2, 0, 1)[::-1])
    tensor = TF.normalize(torch.from_numpy(rgb).float() / 255,
                          [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    result = model(tensor[None].cuda())
    score = result["pred_logits"][0, :, 0].sigmoid()
    polygon = polygons_from_queries(result["pred_boxes"][0], result["pred_angles"][0])
    polygon *= length
    center = polygon.mean(dim=1)
    keep = (score >= 1e-4).nonzero().flatten()
    keep = keep[torch.argsort(score[keep], descending=True)]
    scores = score[keep].cpu().tolist()
    points = center[keep].cpu().tolist()
    boxes = polygon[keep].flatten(1).cpu().tolist()
    return [dict(prediction_id=i, category_id=0, score=s, point_xy=p, obb_polygon_xy=b)
            for i, (s, p, b) in enumerate(zip(scores, points, boxes))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Upstream Oriented-DETR checkout")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/WakeShip"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(args.repo, args.weights)
    label_dir = Path(__file__).resolve().parents[1] / "data/benchmark/table1/labels"
    roster = label_dir / f"gt_full_{args.split}.jsonl"
    if not roster.is_file():
        roster = args.data / "benchmark/table1/labels" / roster.name
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with roster.open(encoding="utf-8") as src, args.predictions.open("x", encoding="utf-8") as out:
        for line in src:
            row = json.loads(line)
            info = {k: row[k] for k in ("image_id", "file_name", "width", "height")}
            info["predictions"] = detect(model, args.data / "images" / info["file_name"],
                                         info["width"], info["height"])
            out.write(json.dumps(info, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
