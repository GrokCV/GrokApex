# Training ApexDet

**English** · [简体中文](training.zh-CN.md) · [GrokApex](../README.md)

Run the commands from the repository root. Install the dependencies in `requirements.txt` and extract `WakeShip.zip` into `data/`. [Dataset download](../README.md)

The repository includes the training and validation annotations used in Table 1. The default configuration loads both files. [Training annotations](../data/benchmark/table1/training/instances_train.json) · [Validation annotations](../data/benchmark/table1/training/instances_val.json)

Download the official D-FINE-S COCO initialization and save it as `weights/dfine_s_coco.pth`. [Download dfine_s_coco.pth (41.8 MB)](https://huggingface.co/Peterande/D-FINE/resolve/19214e91f5ce4c1e609022c38b1fc953c47404e7/dfine_s_coco.pth)

The training script verifies the SHA-256 digest of the initialization weights.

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
