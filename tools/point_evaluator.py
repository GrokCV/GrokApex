"""WakeShip v1.3.1 point matching and 101-point AP, in original image pixels."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TARGET_POINT_FIELD = 'hull_center_xy'
TARGET_POINT_NAME = 'GT hull center'
PILOT_DIR = 'labels'
LABEL_PROTOCOL_SHA256 = '5e7ca9e477e99486307273a4d20f8132151deecb5fdc214dfaf2c41a49812046'
ANNOTATION_SOURCE_SHA256 = '532c742cb86091a7a6e169e85dfe04adbda840df9c751fc16716721d2162f4b6'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite_number(value: Any, name: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f'{name}: finite number required')
    return float(value)


def point(value: Any, name: str) -> tuple[float, float]:
    require(isinstance(value, list) and len(value) == 2, f'{name}: [x,y] required')
    return finite_number(value[0], name+'.x'), finite_number(value[1], name+'.y')


def polygon(value: Any, name: str) -> tuple[tuple[float, float], ...]:
    require(isinstance(value, list) and len(value) == 4, f'{name}: four vertices required')
    return tuple(point(v, name) for v in value)


def flat_polygon_center(value: Any, name: str) -> tuple[float, float]:
    require(isinstance(value, list) and len(value) == 8,
            f'{name}: flattened four-vertex polygon required')
    vertices = tuple((finite_number(value[i], name+'.x'),
                      finite_number(value[i + 1], name+'.y'))
                     for i in range(0, 8, 2))
    return (sum(x for x, _ in vertices) / 4.,
            sum(y for _, y in vertices) / 4.)


def parse_jsonl(path: Path) -> list[dict]:
    output = []
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            require(bool(line.strip()), f'{path}:{number}: blank row')
            def reject(token):
                raise ValueError(f'{path}:{number}: nonfinite JSON {token}')
            row = json.loads(line, parse_constant=reject)
            require(isinstance(row, dict), f'{path}:{number}: object required')
            output.append(row)
    return output


def image_id(value: Any, context: str) -> int:
    require(type(value) is int, f'{context}: integer image_id required')
    return value


def unique_ids(items: list[dict], field: str, context: str) -> None:
    ids = [str(item[field]) for item in items]
    require(len(ids) == len(set(ids)), f'{context}: duplicate {field} after string conversion')


def validate_label_package(root: Path, split: str) -> tuple[dict, dict, list[str]]:
    protocol_path = root / PILOT_DIR / 'protocol_manifest.json'
    require(sha256(protocol_path) == LABEL_PROTOCOL_SHA256,
            'Label protocol SHA-256 differs from evaluator v1.3.1 lock')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    require(protocol['status'] == 'pilot_heuristic_not_gold', 'Unexpected label status')
    require(protocol.get('schema') == 'wakeship_point_manifest_pilot.v2',
            'V-pair motion labels require manifest schema v2')
    require(protocol['annotation_sha256'] == ANNOTATION_SOURCE_SHA256,
            'Annotation source hash mismatch in label protocol')
    split_file = root / 'splits' / f'{split}.txt'
    require(sha256(split_file) == protocol['split_sha256'][split], 'Split hash mismatch')
    names = split_file.read_text(encoding='utf-8').splitlines()
    require(len(names) == len(set(names)) == protocol['splits'][split]['images'], 'Invalid split roster')
    files = {}
    for track in ('weak', 'full'):
        for kind in ('gt', 'ignore'):
            name = f'{kind}_{track}_{split}.jsonl'
            path = root / PILOT_DIR / name
            require(sha256(path) == protocol['file_sha256'][name], f'Label hash mismatch: {name}')
            files[(track, kind)] = path
    return protocol, files, names


def load_labels(files: dict, names: list[str], protocol: dict, split: str) -> dict:
    tracks = {}
    for track in ('weak', 'full'):
        gt_rows = parse_jsonl(files[(track, 'gt')])
        ignore_rows = parse_jsonl(files[(track, 'ignore')])
        require([r.get('file_name') for r in gt_rows] == names, f'{track}: GT roster mismatch')
        require([r.get('file_name') for r in ignore_rows] == names, f'{track}: ignore roster mismatch')
        rows = {}
        target_count = 0
        for gt, ignore in zip(gt_rows, ignore_rows):
            id_ = image_id(gt.get('image_id'), 'GT')
            require(id_ == image_id(ignore.get('image_id'), 'ignore') and id_ not in rows,
                    f'{track}: image ID mismatch/duplicate')
            require(gt['file_name'] == ignore['file_name'], f'{track}: file name mismatch')
            require(type(gt['width']) is int and type(gt['height']) is int and
                    gt['width'] > 0 and gt['height'] > 0, 'Invalid image dimensions')
            targets = gt['targets']
            unique_ids(targets, 'target_id', f'{track} image {id_}')
            for item in targets:
                point(item[TARGET_POINT_FIELD], TARGET_POINT_NAME)
                require(item.get('motion_state') == 'moving',
                        'V-paired GT must be moving; unset/stationary targets are invalid')
                if track == 'weak':require(item['hull_unresolvable'] is True, 'Invalid weak GT')
            regions = []
            for field in ('ignore_obbs', 'ignore_points', 'ignore_polygons'):
                for item in ignore[field]:
                    if field == 'ignore_points':
                        center = point(item['center_xy'], 'ignore point')
                        margin = finite_number(item['radius_px'], 'radius_px')
                        require(margin >= 0, 'Negative ignore radius')
                        regions.append(('circle', center, margin))
                    else:
                        vertices = polygon(item['polygon_xy'], field)
                        margin = finite_number(item['margin_px'], 'margin_px')
                        require(margin >= 0, 'Negative ignore margin')
                        regions.append(('polygon', vertices, margin))
            rows[id_] = dict(image_id=id_, file_name=gt['file_name'], width=gt['width'],
                             height=gt['height'], targets=targets, regions=index_regions(regions))
            target_count += len(targets)
        require(target_count == protocol['splits'][split][f'{track}_targets'] and target_count > 0,
                f'{track}: GT count mismatch or zero')
        tracks[track] = rows
    require(set(tracks['weak']) == set(tracks['full']), 'Track image lists differ')
    return tracks


def distance(a, b) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])


def segment_distance(p, a, b) -> float:
    dx, dy = b[0]-a[0], b[1]-a[1]
    denominator = dx*dx + dy*dy
    t = max(0., min(1., ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/denominator)) if denominator else 0.
    return distance(p, (a[0]+t*dx, a[1]+t*dy))


def polygon_distance(p, vertices) -> float:
    # Boundary points have zero distance. The ray test covers the interior.
    segments = list(zip(vertices, vertices[1:]+vertices[:1]))
    edge_distance = min(segment_distance(p, a, b) for a, b in segments)
    if edge_distance <= 1e-10:return 0.
    x, y = p
    inside = False
    for a, b in segments:
        if (a[1] > y) != (b[1] > y):
            crossing = a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1])
            if x < crossing:inside = not inside
    return 0. if inside else edge_distance


def index_regions(regions):
    # Fast rejection outside the expanded bounding box. Keep the exact distance test.
    result = []
    for kind, shape, margin in regions:
        x, y = zip(*([shape] if kind == 'circle' else shape))
        pad = margin + 1e-8
        bounds = (min(x) - pad, max(x) + pad, min(y) - pad, max(y) + pad)
        result.append((bounds, kind, shape, margin))
    return result


def ignored(point_xy, regions) -> bool:
    x, y = point_xy
    for (left, right, top, bottom), kind, shape, margin in regions:
        if not (left <= x <= right and top <= y <= bottom):
            continue
        if (distance(point_xy, shape) if kind == 'circle' else polygon_distance(point_xy, shape)) <= margin:
            return True
    return False


def image_events(row: dict, predictions: list[dict], radius: int) -> list[dict]:
    targets = row['targets']
    matched = set()
    output = []
    for item in sorted(predictions, key=lambda p: (-p['score'], str(p['prediction_id']))):
        xy = item['point_xy']
        nearby = sorted((distance(xy, target[TARGET_POINT_FIELD]), str(target['target_id']))
                        for target in targets
                        if distance(xy, target[TARGET_POINT_FIELD]) <= radius)
        available = next((candidate for candidate in nearby if candidate[1] not in matched), None)
        if available:
            matched.add(available[1]);kind = 'tp'
        elif nearby:kind = 'fp_duplicate'
        elif ignored(xy, row['regions']):kind = 'ignored'
        else:kind = 'fp'
        output.append(dict(score=float(item['score']), image_id=row['image_id'],
                           prediction_id=str(item['prediction_id']), kind=kind))
    return output


def ap101(kinds: np.ndarray, weights: np.ndarray, n_gt: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    require(n_gt > 0, 'Whole track has zero GT')
    valid = kinds != 2
    tp = np.cumsum(weights[valid]*(kinds[valid] == 1), dtype=np.int64)
    fp = np.cumsum(weights[valid]*(kinds[valid] == 0), dtype=np.int64)
    if not len(tp):return 0., tp, fp, np.empty(0), np.empty(0)
    recall = tp/n_gt
    precision = tp/np.maximum(tp+fp, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0,1,101), side='left')
    values = np.zeros(101)
    mask = indices < len(envelope)
    values[mask] = envelope[indices[mask]]
    return float(values.mean()), tp, fp, precision, recall
