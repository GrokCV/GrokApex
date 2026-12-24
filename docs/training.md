# Training ApexDet

**English** · [简体中文](training.zh-CN.md) · [GrokApex](../README.md)

Run the commands from the repository root. Install the dependencies in `requirements.txt`, extract the Google Drive `WakeShip.zip` into `data/`, and place the D-FINE-S COCO initialization at `weights/dfine_s_coco.pth`. See the [project page](../README.md) for the dataset download.

The commands below use the paper’s training configurations. Prepare the COCO annotations specified in those configurations from the experiment archive. Wake-paired training uses `benchmark/table1/training/`, and mixed supervision also uses `benchmark/mixed/instances_train.json`. The general JSONL annotations on Google Drive use the WakeShip dataset format. The training script verifies the following SHA-256 digest for the initialization weights.

```text
48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89
```

## Training on wake-paired targets

```sh
python -m tools.train --config configs/apexdet_wakeship.yml \
  --device cuda --dtype float16 --eval-dtype float32 --seed 20260929 \
  --batch-size 16 --workers 0 --epochs 120 --allow-formal --require-finite-eval
```

The training split has 8,764 images and 9,353 instances. The validation split has 2,922 images and 3,106 instances. The trainer records every epoch in `epoch_progress.json`. Reserve space for 120 resumable checkpoints.

Select the highest full-validation `eval_ema.VAP` among epochs 1–120, choosing the earlier epoch on ties. This joint apex-and-ray validation metric uses the top 100 predictions. The original run selected epoch 106. Table 1 separately scores the 300-query point export on the test set. The implementation uses Smooth L1 for the matched apex coordinates and L1 distance in the matching cost.

The selected inference state is saved to `output/apexdet_wakeship/ema.pth`. For the archived pre-release checkpoint only, `python -m tools.convert_checkpoint checkpoint_epoch106.pth converted.pth` verifies the original file and renames module keys without modifying the tensors.

## Mixed supervision

```sh
python -m tools.train --config configs/apexdet_mixed.yml \
  --device cuda --dtype float16 --eval-dtype float32 --seed 20260929 \
  --batch-size 16 --workers 0 --epochs 120 --allow-formal --require-finite-eval
```

The historical 768-pixel control uses 8,748 images, 38,153 positive hulls and 1,039 ignore quadrilaterals. Of these hulls, 8,331 have paired rays and 29,822 contribute only center and classification targets. A missing pair alone does not establish whether the ship is moving. Ignore regions suppress unmatched negatives while matched positives keep their supervision.

The mixed annotations use the hull center as `apex`. The following two records illustrate the geometry fields of a paired hull and a hull with no ray label.

```json
[
  {"apex": [160.0, 240.0], "ray_valid": true, "rays": [[-0.6, 0.8], [0.6, 0.8]]},
  {"apex": [320.0, 120.0], "ray_valid": false}
]
```

The loader also accepts the legacy `arms` and `arm_valid` fields. Only valid pairs enter the ray loss denominator. A batch with no valid pairs has zero direct ray loss. Validation uses the wake-only validation set for both configurations.

Use `configs/apexdet_mixed_640.yml` for the 640-pixel variant. Each mixed run exports the final EMA state under its own output directory. Pass its configuration to `predict.py` so that the input resolution matches training.

```sh
python predict.py example.jpg --config configs/apexdet_mixed_640.yml \
  --weights output/apexdet_mixed_640/ema.pth
```

The 640-pixel configuration applies the mixed-supervision method to the supplied control split. Its equivalence to the original Table 7 run has not been verified. No Table 7 checkpoint or cross-dataset results are included.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests cover matching, gradient masks, training ignore regions, empty targets, point matching and tied scores. They use synthetic examples and require no dataset download.
