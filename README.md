# GrokApex

[简体中文](README.zh-CN.md) · **English**

**Beyond the Visible Hull: A Unified Apex–Ray Representation for Ship Detection**

ApexDet locates a ship with a single point and describes its wake with two directed rays. When only the hull is annotated, the ship center still supervises detection. The model receives no ray target for that instance.

[Checkpoints](https://github.com/GrokCV/GrokApex/releases) · [Evaluation protocol](docs/evaluation.md) · [Training and mixed supervision](docs/training.md) · [Model code](apexdet/models/apex_ray/model.py)

[![ApexDet architecture showing AQI and RCGA](assets/apexdet-overview.png)](assets/apexdet-overview.png)

*Figure 3. AQI initializes candidate ship locations and ray pairs. RCGA samples features near each apex and along its rays as the decoder refines the geometry.*

## WakeShip results

Single-view inference on the 2,922 test images in Table 1. AP is reported in percent. The distance tolerance is measured in original-image pixels.

| Detector | Backbone | Parameters | Hard AP@8 | Hard AP@12 | Hard AP@16 | Full AP@8 | Full AP@12 | Full AP@16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ApexDet** | HGNetv2-B0 | **13.26 M** | **88.64** | **92.18** | **93.78** | **91.16** | **94.67** | **95.79** |
| Oriented-DETR | ResNet-50 | 57.06 M | 80.02 | 82.75 | 84.33 | 91.13 | 93.58 | 94.85 |

**Hard** contains the 1,246 targets whose hull outlines are difficult to resolve. **Full** includes all 3,047 wake-paired targets, including Hard. Both tracks use the same images. See [evaluation](docs/evaluation.md) for recall at 0.1 false positives per image, matching rules and the Oriented-DETR baseline.

## Detection examples

Four scenes from Figure 6. The yellow square in each overview marks the area enlarged to its right. Green boxes show Oriented-DETR predictions. Green points and rays show ApexDet predictions. A dashed red circle marks a missed ship. Select an image to enlarge it.

| Scene and crop | Ground truth | Oriented-DETR | ApexDet |
| :---: | :---: | :---: | :---: |
| [![Neighboring vessels · Scene and crop](assets/wakeship/scene-1.png)](assets/wakeship/scene-1.png) | [![Neighboring vessels · Ground truth](assets/wakeship/annotation-1.png)](assets/wakeship/annotation-1.png) | [![Neighboring vessels · Oriented-DETR](assets/wakeship/oriented-detr-1.png)](assets/wakeship/oriented-detr-1.png) | [![Neighboring vessels · ApexDet](assets/wakeship/apexdet-1.png)](assets/wakeship/apexdet-1.png) |
| [![White water · Scene and crop](assets/wakeship/scene-2.png)](assets/wakeship/scene-2.png) | [![White water · Ground truth](assets/wakeship/annotation-2.png)](assets/wakeship/annotation-2.png) | [![White water · Oriented-DETR](assets/wakeship/oriented-detr-2.png)](assets/wakeship/oriented-detr-2.png) | [![White water · ApexDet](assets/wakeship/apexdet-2.png)](assets/wakeship/apexdet-2.png) |
| [![Curved wake · Scene and crop](assets/wakeship/scene-3.png)](assets/wakeship/scene-3.png) | [![Curved wake · Ground truth](assets/wakeship/annotation-3.png)](assets/wakeship/annotation-3.png) | [![Curved wake · Oriented-DETR](assets/wakeship/oriented-detr-3.png)](assets/wakeship/oriented-detr-3.png) | [![Curved wake · ApexDet](assets/wakeship/apexdet-3.png)](assets/wakeship/apexdet-3.png) |
| [![Faint wake · Scene and crop](assets/wakeship/scene-4.png)](assets/wakeship/scene-4.png) | [![Faint wake · Ground truth](assets/wakeship/annotation-4.png)](assets/wakeship/annotation-4.png) | [![Faint wake · Oriented-DETR](assets/wakeship/oriented-detr-4.png)](assets/wakeship/oriented-detr-4.png) | [![Faint wake · ApexDet](assets/wakeship/apexdet-4.png)](assets/wakeship/apexdet-4.png) |

## Run ApexDet on one image

Use Python 3.11 with PyTorch 2.5.1 and torchvision 0.20.1. Save the ApexDet checkpoint in `weights/` and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python predict.py example.jpg --weights weights/apexdet_wakeship_table1_ema.pth
```

For CPU inference, append `--device cpu`. Each detection has the same index in `scores`, `apex` and `rays`. The apex is an `[x, y]` point in the original image. The rays are an unordered pair of signed unit vectors on the resized image. For a non-square original image, multiply their components by the original width and height, then normalize.

## Reproduce Table 1

Unpack the WakeShip images and the separate `wakeship-benchmark.tar.gz` annotation package under `data/WakeShip/`. The [benchmark package](docs/evaluation.md) provides the paper splits, training annotations and evaluation ignore regions. The general WakeShip test split contains additional images.

```sh
tar -xzf wakeship-benchmark.tar.gz -C data/WakeShip
python evaluate.py --weights weights/apexdet_wakeship_table1_ema.pth \
  --predictions output/apexdet.jsonl --output output/apexdet_metrics.json
```

The command exports predictions and scores both tracks. Use fresh output paths. To score an existing file, omit `--weights` and specify the JSONL file with `--predictions`. The [evaluation guide](docs/evaluation.md) includes commands for both detectors.

## Train with or without ray labels

| Configuration | Training supervision | Input |
| --- | --- | --- |
| [ApexDet, Table 1](configs/apexdet_wakeship.yml) | Wake-paired points and rays | 768 × 768 |
| [Mixed supervision](configs/apexdet_mixed.yml) | Points for all eligible hulls, rays where available | 768 × 768 |
| [Mixed supervision, 640](configs/apexdet_mixed_640.yml) | Same training annotations at a different resolution | 640 × 640 |

For hull-only instances, `ray_valid: false` removes the ray term from Hungarian matching, the decoder losses at every layer and the dense proposal loss. Classification and position supervision remain active. See [training](docs/training.md) for commands, data formats and checkpoint selection. The two reference checkpoints cover Table 1. The mixed configurations are provided for training. The 640-pixel variant has not been validated against Table 7.

## Paper to code

| Component | Implementation |
| --- | --- |
| ApexDet | [Model](apexdet/models/apex_ray/model.py) · [Decoder](apexdet/models/apex_ray/decoder.py) |
| Ray-Conditioned Geometric Attention (RCGA) | [Sampling and attention](apexdet/models/apex_ray/rcga.py) · [Aggregation](apexdet/models/dfine/dfine_decoder.py) |
| Apex-Anchored Query Initialization (AQI) | [Dense proposals and query initialization](apexdet/models/apex_ray/query_initialization.py) |
| Apex–Ray geometry | [Position embedding](apexdet/models/apex_ray/position_embedding.py) · [Ray distances](apexdet/models/geometry/geometry.py) |
| Whole-instance optimization | [Matcher](apexdet/models/geometry/matcher.py) · [Losses](apexdet/models/apex_ray/criterion.py) · [Supervision masks](apexdet/models/geometry/supervision.py) |

## Checkpoints and credits

| File | Selection |
| --- | --- |
| `apexdet_wakeship_table1_ema.pth` | Epoch 106 EMA, highest validation joint AP |
| `oriented_detr_wakeship_table1_epoch45.pth` | Epoch 45, four-scale baseline with 900 queries |

Verify the [file checksums](docs/evaluation.md) before loading. The implementation builds on D-FINE and RT-DETR. Upstream notices are preserved in the source and [license](LICENSE). The baseline exporter uses the [Oriented-DETR](https://github.com/zhaozeyang108/Oriented-DETR) implementation.
