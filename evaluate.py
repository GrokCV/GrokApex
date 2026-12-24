"""Score WakeShip Table 1 point predictions, optionally exporting ApexDet first."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools import point_evaluator as pe


TRACKS = [(key, radius) for key in ("weak", "full") for radius in (8, 12, 16)]


def export(weights, images, reference, path, device):
    from PIL import Image
    from predict import load_detector, predict

    detector, post = load_detector(weights, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in reference.values():
            info = {key: row[key] for key in ("image_id", "file_name", "width", "height")}
            with Image.open(images / info["file_name"]) as image:
                pe.require(image.size == (info["width"], info["height"]), "Wrong image dimensions")
                result = predict(image, detector, post, device)
            records = [dict(prediction_id=i, category_id=0, score=s, point_xy=p)
                       for i, (s, p) in enumerate(zip(result["scores"], result["apex"], strict=True))]
            info.update(native_query_count=300, candidate_count_before_max_det=len(records),
                        truncated_by_max_det=False, predictions=records)
            stream.write(json.dumps(info, allow_nan=False) + "\n")


def check_predictions(row, reference, seen, obb):
    key = pe.image_id(row.get("image_id"), "prediction")
    pe.require(key in reference and key not in seen, f"Unknown or duplicate image {key}")
    seen.add(key)
    for field in ("file_name", "width", "height"):
        pe.require(row.get(field) == reference[key][field], f"{key} has inconsistent {field}")
    items = row.get("predictions")
    pe.require(isinstance(items, list) and len(items) <= 1000, f"Invalid prediction list for {key}")
    candidate_count = row.get("candidate_count_before_max_det", len(items))
    pe.require(type(candidate_count) is int and candidate_count >= 0 and
               len(items) == min(candidate_count, 1000), f"Candidate count mismatch for {key}")
    truncated = row.get("truncated_by_max_det", False)
    pe.require(type(truncated) is bool and truncated == (candidate_count > 1000),
               f"Inconsistent truncation metadata for {key}")
    pe.unique_ids(items, "prediction_id", f"Image {key}")
    for pred in items:
        pe.require(0 <= pe.finite_number(pred["score"], "score") <= 1, "Invalid confidence")
        xy = pe.point(pred["point_xy"], "point_xy")
        if obb or "obb_polygon_xy" in pred:
            center = pe.flat_polygon_center(pred.get("obb_polygon_xy"), "obb_polygon_xy")
            pe.require(pe.distance(center, xy) <= 0.25, f"OBB center mismatch for {key}")
    return key, items


def summarize(kinds, ends, total, images):
    ap = pe.ap101(kinds, np.ones(len(kinds), dtype=np.int32), total)[0]
    # A confidence threshold always accepts the entire group of equal scores.
    tp = np.cumsum(kinds == 1)[ends]
    fp = np.cumsum(kinds == 0)[ends]
    recall = tp[fp <= 0.1 * images].max(initial=0) / total
    return dict(ap=100 * ap, recall_at_0_1_fppi=100 * recall, targets=total,
                ignored=int((kinds == 2).sum()))


def score(path, labels, obb=False, *, match=pe.image_events):
    reference = labels["full"]
    seen = set()
    # Store compact arrays instead of retaining six copies of every detection.
    capacity = 1000 * len(reference)
    scores = np.empty(capacity, dtype=np.float64)
    ids = np.empty(capacity, dtype=np.int64)
    ranks = np.empty(capacity, dtype=np.int32)
    kinds = np.empty((len(TRACKS), capacity), dtype=np.int8)
    offset = 0
    codes = {"tp": 1, "fp": 0, "fp_duplicate": 0, "ignored": 2}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            key, items = check_predictions(json.loads(line), reference, seen, obb)
            block = slice(offset, offset + len(items))
            for j, (track, radius) in enumerate(TRACKS):
                events = match(labels[track][key], items, radius)
                if j == 0:
                    scores[block] = [e["score"] for e in events]
                    ids[block] = key
                    ranks[block] = np.arange(len(events))
                kinds[j, block] = [codes[e["kind"]] for e in events]
            offset += len(items)
    pe.require(seen == set(reference), "One prediction row per image is required, including empty rows")
    order = np.lexsort((ranks[:offset], ids[:offset], -scores[:offset]))
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True]) if offset else order
    result = {}
    for j, (track, radius) in enumerate(TRACKS):
        total = sum(len(row["targets"]) for row in labels[track].values())
        name = "Hard" if track == "weak" else "Full"
        result.setdefault(name, {})[str(radius)] = summarize(kinds[j, order], ends, total, len(seen))
    return dict(images=len(seen), predictions=offset, metrics_percent=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/WakeShip"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--predictions", type=Path, required=True, help="Existing JSONL or new export path")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights", type=Path, help="Export ApexDet predictions before scoring")
    source.add_argument("--obb", action="store_true", help="Require the OBB polygon for every detection")
    parser.add_argument("--protocol", choices=["table1", "wakenet"], default="table1",
                        help="Hull-center protocol or the original WakeNet apex protocol")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    wakenet = args.protocol == "wakenet"
    if wakenet and (args.split != "test" or args.weights or args.obb):
        parser.error("The WakeNet protocol requires existing point predictions on the test split")
    root = pe.TABLE1_DIR
    split_file = root.parents[1] / "splits" / f"table1_{args.split}.txt"
    if not wakenet and not (root / pe.PILOT_DIR / "protocol_manifest.json").is_file():
        root = args.data / "benchmark/table1"
        split_file = None
    protocol, files, names = pe.validate_label_package(
        root, args.split, split_file=split_file, wakenet=wakenet
    )
    labels = pe.load_labels(files, names, protocol, args.split, wakenet=wakenet)
    if args.weights:
        export(args.weights, args.data / "images", labels["full"], args.predictions, args.device)
    match = pe.wakenet_image_events if wakenet else pe.image_events
    result = score(args.predictions, labels, args.obb, match=match)
    result.update(split=args.split, protocol=args.protocol, predictions_sha256=pe.sha256(args.predictions))
    formatted = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(formatted + "\n")
    print(formatted)


if __name__ == "__main__":
    main()
