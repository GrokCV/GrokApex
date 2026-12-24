# WakeShip point evaluation

**English** · [简体中文](evaluation.zh-CN.md) · [GrokApex](../README.md)

## Data setup

Download and extract `WakeShip.zip` as described on the project page. The Google Drive archive uses the general dataset splits, with 3,619 test images. [WakeShip dataset](../README.md)

The repository includes the Table 1 evaluation targets and ignore regions. After downloading the images and the model checkpoint, run the command below. The scorer validates the evaluation files before use.

The default dataset root is `data/WakeShip/`. To choose a different root, use `--data /path/to/WakeShip`. Use `--split val` for the validation split of the same protocol.

## ApexDet

```sh
python evaluate.py --weights weights/apexdet_wakeship_table1_ema.pth \
  --predictions output/apexdet.jsonl --output output/apexdet_metrics.json
```

The export uses a single 768 × 768 RGB view, FP32, 300 queries, a confidence floor of 0.0001 and no final NMS. TF32 is disabled for cuDNN and matrix multiplication. AQI selects local peaks before decoding. The checkpoint contains 810 tensors and buffers, loaded with strict key matching.

The JSON reports AP@8, AP@12, and AP@16 for Hard and Full. Read AP@12 from `metrics_percent.Hard["12"].ap` and `metrics_percent.Full["12"].ap`.

## Matching and reporting

For each track and radius, sort predictions by decreasing score. Match to the closest unmatched hull center within the inclusive radius. An additional detection near an already matched target counts as a false positive. Only then can an unmatched detection be ignored by a designated region. The Hard track is called `weak` in the label files.

AP averages interpolated precision at 101 recall levels. The global ordering breaks score ties by image ID and then the string representation of prediction ID. Recall uses the highest recall attainable with at most 0.1 false positives per image. A threshold includes all predictions tied at that score.

The WakeNet row in Table 1 uses annotated wake apexes. To score existing WakeNet predictions, use `python evaluate.py --protocol wakenet --predictions output/wakenet.jsonl`.

See [Table 1](../README.md) for the full results.
