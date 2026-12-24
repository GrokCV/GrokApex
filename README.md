# ApexDet

ApexDet predicts a ship apex and two directed wake rays. This release contains the original WakeShip Table 1 model from *Beyond the Visible Hull: A Unified Apex–Ray Representation for Ship Detection*.

| Checkpoint | Backbone | Parameters | Hard AP@8 | Full AP@8 |
| --- | --- | ---: | ---: | ---: |
| WakeShip, epoch 106 EMA | HGNetv2-B0 | 13,260,472 | 88.64 | 91.16 |

These are the paper's test results on WakeShip v1.3.1. AP@8 uses a localization tolerance of eight original-image pixels. The Hard and Full subsets contain 1,246 and 3,047 targets across 2,922 test images.

## Inference

Use Python 3.11 and a compatible PyTorch 2.5.1 / torchvision 0.20.1 installation. Download the ApexDet checkpoint from [GitHub Releases](https://github.com/GrokCV/GrokApex/releases) and save it under `weights/`. From the repository root, run

```sh
python -m pip install -r requirements.txt
python predict.py example.jpg --weights weights/apexdet_wakeship_table1_ema.pth
```

Use `--device cpu` for CPU inference. Each index in the JSON arrays identifies one detection. `scores` gives its confidence, `apex` gives the ship position in original-image pixels, and `rays` gives the unordered pair of unit vectors in the resized image coordinate system. The x axis points right and the y axis points down. To draw a direction on a non-square original image, scale its x and y components by the original width and height respectively, then normalize.

The Table 1 export uses a single 768 × 768 RGB view, FP32, 300 queries, a score floor of 0.0001, and no final NMS. The 3 × 3 peak selection in AQI occurs before decoding.

## From the paper to the implementation

| Paper component | Implementation |
| --- | --- |
| ApexDet, Figure 3 | [ApexDet](apexdet/models/apex_ray/model.py) |
| Apex-Anchored Query Initialization (AQI), §3.3 | [Dense proposal head and query initialization](apexdet/models/apex_ray/query_initialization.py) |
| Ray-Conditioned Geometric Attention (RCGA), §3.2 | [Ray-conditioned sampling locations and attention logits](apexdet/models/apex_ray/rcga.py), [multi-scale attention aggregation](apexdet/models/dfine/dfine_decoder.py) |
| Apex–Ray position embedding and iterative refinement | [Position embedding](apexdet/models/apex_ray/position_embedding.py), [decoder state and geometry updates](apexdet/models/apex_ray/decoder.py) |
| Whole-instance matching and optimization, §3.4 | [WholeInstanceMatcher](apexdet/models/geometry/matcher.py), [ApexRayCriterion](apexdet/models/apex_ray/criterion.py) |

In the decoder, `pred_apex` holds normalized apex positions and `pred_rays` holds the two signed unit directions per query. The dataset reader accepts the original WakeShip annotation field `arms`.

## Training on the paper split

Set the image and annotation paths in [the WakeShip configuration](configs/apexdet_wakeship.yml). It includes the digests of the original training and validation annotations. Provide the D-FINE-S COCO initialization as `weights/dfine_s_coco.pth` (SHA-256 `48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89`). The original training command uses

```sh
python -m tools.train --device cuda --dtype float16 --eval-dtype float32 --seed 20260929 --batch-size 16 --workers 0 --epochs 120 --allow-formal --require-finite-eval
```

Table 1 uses the EMA checkpoint with the highest full-validation joint apex-and-ray AP (logged as `eval_ema.VAP`, top 100 predictions). The highest value across the 120 saved epochs occurred at epoch 106. The test table uses the separate 300-query point-localization protocol described above.

## WakeShip Table 1 checkpoints

The ApexDet checkpoint, `apexdet_wakeship_table1_ema.pth`, contains only the 810 named model tensors and buffers. Load the state dictionary with `strict=True`. SHA-256 for the release asset is `89d882fe4a1e113dca867c4237313ee60b39dd4bc0111ed62ac017d5fc450ba6`.

Owners of the original training checkpoint can also export its EMA tensors with `python -m tools.convert_checkpoint checkpoint_epoch106.pth converted.pth`. The converter checks the source digest and maps module names without changing tensor values.

The Oriented-DETR baseline asset, `oriented_detr_wakeship_table1_epoch45.pth`, contains the model state under `model`. Use the author's 4-scale ResNet-50 model with 900 queries and set `num_classes=1` for WakeShip. The epoch-45 checkpoint gives 80.02 Hard AP@8 and 91.13 Full AP@8.

The implementation builds on D-FINE and RT-DETR. Upstream notices are preserved in the source and [license](LICENSE).
