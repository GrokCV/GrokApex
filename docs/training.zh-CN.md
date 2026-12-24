# ApexDet 训练指南

**简体中文** · [English](training.md) · [返回首页](../README.zh-CN.md)

在仓库根目录运行命令。安装 `requirements.txt` 中的依赖，将 Google Drive 的 `WakeShip.zip` 解压到 `data/`，再把 D-FINE-S 的 COCO 预训练权重放到 `weights/dfine_s_coco.pth`。下载入口见[项目首页](../README.zh-CN.md)。

下方两套命令对应论文训练配置。训练前还需从原实验归档取得配置指定的 COCO 标注，例如带尾迹目标训练使用 `benchmark/table1/training/`，混合监督训练使用 `benchmark/mixed/instances_train.json`。Google Drive 中的通用 JSONL 标注采用 WakeShip 数据格式。初始化权重的 SHA-256 校验值如下。

```text
48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89
```

## 带尾迹目标训练

```sh
python -m tools.train --config configs/apexdet_wakeship.yml \
  --device cuda --dtype float16 --eval-dtype float32 --seed 20260929 \
  --batch-size 16 --workers 0 --epochs 120 --allow-formal --require-finite-eval
```

训练集包含 8,764 张图像、9,353 个实例。验证集包含 2,922 张图像、3,106 个实例。训练脚本将每轮结果写入 `epoch_progress.json`，并保留可用于续训的检查点。请为 120 轮检查点预留存储空间。

### 如何选择权重

在第 1 至 120 轮中，选择完整验证集上 `eval_ema.VAP` 最高的指数移动平均（EMA）权重。若多轮分数相同，取最早的一轮。原始实验选中第 106 轮。

- **选权重时**，每张图保留置信度最高的 100 个预测，联合评估顶点位置与射线方向。
- **报告表 1 时**，在测试集上导出 300 个查询的预测，按照船位与标注船体中心的距离计算 AP。

训练时，匈牙利匹配使用 L1 距离计算位置代价。匹配完成后，顶点坐标回归使用 Smooth L1 损失。

推理权重保存至 `output/apexdet_wakeship/ema.pth`。如果持有项目重命名前归档的原始第 106 轮检查点，可运行 `python -m tools.convert_checkpoint checkpoint_epoch106.pth converted.pth`。该脚本会校验源文件并转换模块名，保留所有张量的数值。使用当前代码自行训练的权重可直接加载。

## 混合监督训练

```sh
python -m tools.train --config configs/apexdet_mixed.yml \
  --device cuda --dtype float16 --eval-dtype float32 --seed 20260929 \
  --batch-size 16 --workers 0 --epochs 120 --allow-formal --require-finite-eval
```

原有的 768 像素对照实验使用 8,748 张图像和 1,039 个四边形忽略区域。38,153 个正样本按标注情况分为两组。

| 标注情况 | 实例数 | 类别 | 船位 | 射线方向 |
| --- | ---: | :---: | :---: | :---: |
| 船体与尾迹配对 | 8,331 | 监督 | 监督 | 监督 |
| 只有船体标注 | 29,822 | 监督 | 监督 | 跳过 |

缺少配对标注本身不能说明船只是否静止。忽略区域会屏蔽其中未匹配的负样本，已匹配的正样本仍参与训练。

### 如何标记没有射线的目标

混合监督使用船体中心作为 `apex`。下例只展示几何字段。第一条记录提供船位和两条射线，第二条只提供船位。

```json
[
  {"apex": [160.0, 240.0], "ray_valid": true, "rays": [[-0.6, 0.8], [0.6, 0.8]]},
  {"apex": [320.0, 120.0], "ray_valid": false}
]
```

加载器兼容旧版字段 `arms` 和 `arm_valid`。射线损失只对有效配对求平均。如果整个批次都没有有效配对，直接监督射线的损失为零。两套混合监督配置都使用带尾迹目标的验证集。

### 使用 640 × 640 输入

将训练命令中的配置换成 `configs/apexdet_mixed_640.yml` 即可。两套配置分别将最后一轮 EMA 权重导出到各自的输出目录。推理时请指定训练所用的配置，确保输入分辨率一致。

```sh
python predict.py example.jpg --config configs/apexdet_mixed_640.yml \
  --weights output/apexdet_mixed_640/ema.pth
```

640 版本在这套对照实验的数据划分上应用混合监督。它与论文表 7 原始训练的一致性尚未核实。本仓库未提供表 7 权重或跨数据集评测结果。

## 运行测试

```sh
python -m unittest discover -s tests -v
```

测试使用合成样例，覆盖实例匹配、梯度掩码、训练忽略区域、空目标、评测点匹配和相同置信度的处理，无需下载数据集。
