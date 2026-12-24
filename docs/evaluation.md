# WakeShip point evaluation

[简体中文](evaluation.zh-CN.md) · **English** · [GrokApex](../README.md)

## Data setup

Download and extract `WakeShip.zip` as described on the project page. The Google Drive archive uses the general dataset splits, with 3,619 test images. [WakeShip dataset](../README.md)

The command below uses the paper’s Table 1 protocol. Prepare the frozen `benchmark/table1/` directory from the experiment archive under the dataset root. The repository includes the [Table 1 test image list](../data/splits/table1_test.txt) and [validation image list](../data/splits/table1_val.txt). The scorer uses the archived `splits/` and `labels/` under `benchmark/table1/`, including the evaluation targets and ignore regions. The scorer verifies the file hashes.

The default dataset root is `data/WakeShip/`. To choose a different root, use `--data /path/to/WakeShip`. Use `--split val` for the validation split of the same protocol.

### Image lists and scoring annotations

The image lists select the inputs. The evaluation annotations determine how predictions are scored. On the test split, the scorer matches predictions to annotated hull centers, with 1,246 targets in Hard and 3,047 in Full. For example, a clearly visible ship outside Hard can have a designated ignore region. A prediction for that ship is excluded from the Hard false positive count if it matches no Hard target. Ignore regions affect AP and recall.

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
