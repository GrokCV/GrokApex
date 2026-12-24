# WakeShip point evaluation

[简体中文](evaluation.zh-CN.md) · **English** · [GrokApex](../README.md)

Run commands from the project root. Unpack the numbered WakeShip images and the benchmark package under the same root. The benchmark archive contains annotations only.

```text
data/WakeShip/
├── images/
│   ├── satellite/
│   └── uav/
└── benchmark/
    ├── table1/
    │   ├── training/     # instances_train.json and instances_val.json
    │   ├── splits/       # val.txt and test.txt
    │   └── labels/       # protocol manifest, targets and ignore regions
    └── mixed/
        └── instances_train.json
```

The general dataset test split has 3,619 images. The Table 1 roster fixes 2,922 images, target identities and ignore regions. The scorer checks the manifest and split hashes before evaluation. Use `--data /path/to/WakeShip` for a different root and `--split val` for validation.

## ApexDet

```sh
python evaluate.py --weights weights/apexdet_wakeship_table1_ema.pth \
  --predictions output/apexdet.jsonl --output output/apexdet_metrics.json
```

The export uses a single 768 × 768 RGB view, FP32, 300 queries, a confidence floor of 0.0001 and no final NMS. TF32 is disabled for cuDNN and matrix multiplication. AQI selects local peaks before decoding. The checkpoint contains 810 tensors and buffers, loaded with strict key matching.

## Oriented-DETR

Use the upstream [Oriented-DETR checkout](https://github.com/zhaozeyang108/Oriented-DETR/tree/ceed927be139dfc3d03e8380894cf683131e7f37) with its compiled deformable attention operator available on the Python import path. The reference exporter ran in a separate Python 3.8 environment with PyTorch 1.12.1 and CUDA 11.3. The baseline uses the four-scale ResNet-50 configuration with one class and 900 queries.

```sh
python tools/export_oriented_detr.py --repo /path/to/Oriented-DETR \
  --weights weights/oriented_detr_wakeship_table1_epoch45.pth \
  --predictions output/oriented_detr.jsonl
```

Return to the ApexDet environment to score the file.

```sh
python evaluate.py --obb --predictions output/oriented_detr.jsonl \
  --output output/oriented_detr_metrics.json
```

The OBB center is the mean of its four corners. The scorer checks that the supplied point lies within 0.25 pixels of that center.

## Matching and reporting

For each track and radius, sort predictions by decreasing score. Match to the closest unmatched hull center within the inclusive radius. An additional detection near an already matched target counts as a false positive. Only then can an unmatched detection be ignored by a designated region. The Hard track is called `weak` in the label files.

AP averages interpolated precision at 101 recall levels. The global ordering breaks score ties by image ID and then the string representation of prediction ID. Recall uses the highest recall attainable with at most 0.1 false positives per image. A threshold includes all predictions tied at that score.

| Detector | Hard R@8 | Hard R@16 | Full R@8 | Full R@16 |
| --- | ---: | ---: | ---: | ---: |
| ApexDet | 90.37 | 94.14 | 91.24 | 95.04 |
| Oriented-DETR | 86.04 | 89.17 | 90.84 | 94.09 |

## Score another detector

Supply one JSON object per image, including empty `predictions` lists. Copy image IDs, filenames and dimensions from the benchmark records in `labels/gt_full_test.jsonl`. Use original-image pixels, a unique prediction ID per image and at most 1,000 predictions per image. The following line illustrates the format.

```json
{"image_id":8,"file_name":"satellite/wakeship_000009.jpg","width":768,"height":768,"predictions":[{"prediction_id":0,"category_id":0,"score":0.91,"point_xy":[112.3,405.1]}]}
```

Add `obb_polygon_xy` as a flat list of eight coordinates for OBB evaluation. Run `python evaluate.py --predictions output/custom.jsonl`. The scorer needs only NumPy and the annotation package.

## SHA-256

```text
89d882fe4a1e113dca867c4237313ee60b39dd4bc0111ed62ac017d5fc450ba6  apexdet_wakeship_table1_ema.pth
d0ac947c7b1600da15fec66e47af1ee3dad1f843f15c0189b9ff3032c716bb36  oriented_detr_wakeship_table1_epoch45.pth
40ada12656d576638b3ea6aa77a45cede1a24a5d8c12a1362908c229dfa43168  wakeship-benchmark.tar.gz
```
