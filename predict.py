"""Run single-view ApexDet inference on one RGB image."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from apexdet.core import YAMLConfig


CONFIG = Path(__file__).resolve().parent / "configs/apexdet_wakeship.yml"


def load_detector(weights, device, config_path=CONFIG):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    config = YAMLConfig(str(config_path))
    detector = config.model.to(device).float().eval()
    detector.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    postprocessor = config.postprocessor.to(device).float().eval()
    postprocessor.num_top_queries = 300
    postprocessor.inference_size = config.yaml_cfg["eval_spatial_size"]
    return detector, postprocessor


@torch.inference_mode()
def predict(image, detector, postprocessor, device, score_floor=1e-4):
    rgb = image.convert("RGB")
    resized = TF.resize(rgb, postprocessor.inference_size, interpolation=InterpolationMode.BILINEAR, antialias=True)
    outputs = detector(TF.to_tensor(resized).unsqueeze(0).to(device))
    result = postprocessor(outputs, torch.tensor([rgb.size], device=device))[0]
    keep = result["scores"] >= score_floor
    return {key: result[key][keep].cpu().tolist() for key in ("scores", "apex", "rays")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-floor", type=float, default=1e-4)
    args = parser.parse_args()
    detector, postprocessor = load_detector(args.weights, args.device, args.config)
    with Image.open(args.image) as image:
        print(json.dumps(predict(image, detector, postprocessor, args.device, args.score_floor), allow_nan=False))
