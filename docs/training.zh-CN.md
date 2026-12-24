# ApexDet 训练指南

[English](training.md) · **简体中文** · [返回首页](../README.zh-CN.md)

在仓库根目录运行命令。安装 `requirements.txt` 中的依赖，把 `WakeShip.zip` 解压到 `data/`。[数据集下载](../README.zh-CN.md)

论文表 1 使用的训练和验证标注已放在仓库中，默认配置会直接读取这两个文件。[训练标注](../data/benchmark/table1/training/instances_train.json) · [验证标注](../data/benchmark/table1/training/instances_val.json)

从 D-FINE 官方仓库下载 COCO 初始化权重，保存为 `weights/dfine_s_coco.pth`。[下载 dfine_s_coco.pth（41.8 MB）](https://huggingface.co/Peterande/D-FINE/resolve/19214e91f5ce4c1e609022c38b1fc953c47404e7/dfine_s_coco.pth)

训练脚本会核对初始化权重的 SHA-256 校验值。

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
