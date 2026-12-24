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

## Matching and reporting

For each track and radius, sort predictions by decreasing score. Match to the closest unmatched hull center within the inclusive radius. An additional detection near an already matched target counts as a false positive. Only then can an unmatched detection be ignored by a designated region. The Hard track is called `weak` in the label files.

AP averages interpolated precision at 101 recall levels. The global ordering breaks score ties by image ID and then the string representation of prediction ID. Recall uses the highest recall attainable with at most 0.1 false positives per image. A threshold includes all predictions tied at that score.

See [Table 1](../README.md) for the full results.
